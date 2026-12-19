use nlcl_core::message_bus::*;
use nlcl_core::message_bus::envelope::{Envelope, EnvelopePayload, Layer, Topic};
use nlcl_core::message_bus::signing;
use uuid::Uuid;

fn env(topic: &str, sender: &str, payload: EnvelopePayload) -> Envelope {
    Envelope {
        event_id: Uuid::new_v4(),
        trace_id: Uuid::new_v4(),
        span_id: Uuid::new_v4(),
        parent_span_id: None,
        layer: Layer::Kernel,
        component: "test".into(),
        topic: Topic::new(topic),
        payload,
        tenant_id: "default".into(),
        timestamp: "1970-01-01T00:00:00Z".into(),
        sender_id: sender.into(),
        signature: vec![],
    }
}

#[tokio::test]
async fn signed_publish_roundtrip() {
    let (bus, handle) = MessageBus::start(MessageBusConfig::default()).await.unwrap();
    let key = signing::generate_signing_key();
    handle.register_verifier("a", key.verifying_key());
    let mut rx = handle.subscribe(Topic::new("t1"));
    let e = env("t1", "a", EnvelopePayload::Event { name: "tick".into(), body: serde_json::json!({"n": 1}) });
    handle.publish(Topic::new("t1"), e, &key).unwrap();
    let got = rx.recv().await.unwrap();
    assert_eq!(got.sender_id, "a");
    bus.shutdown().await;
}

#[tokio::test]
async fn unknown_sender_and_bad_signature_dead_letter() {
    let (bus, handle) = MessageBus::start(MessageBusConfig::default()).await.unwrap();
    // unknown sender
    let key = signing::generate_signing_key();
    handle.publish(Topic::new("t"), env("t", "ghost", EnvelopePayload::Event { name: "x".into(), body: serde_json::Value::Null }), &key).unwrap();
    // known sender but a different key signs (invalid signature)
    let real = signing::generate_signing_key();
    handle.register_verifier("real", real.verifying_key());
    let other = signing::generate_signing_key();
    handle.publish(Topic::new("t"), env("t", "real", EnvelopePayload::Event { name: "y".into(), body: serde_json::Value::Null }), &other).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let reasons = handle.dead_letter_reasons();
    assert!(reasons.contains(&"unknown_sender".to_string()));
    assert!(reasons.contains(&"invalid_signature".to_string()));
    assert_eq!(handle.dead_letter_count(), 2);
    bus.shutdown().await;
}

#[tokio::test]
async fn payload_too_large_rejected() {
    let (bus, handle) = MessageBus::start(MessageBusConfig { max_payload_bytes: 64, ..Default::default() }).await.unwrap();
    let key = signing::generate_signing_key();
    let big = "x".repeat(200);
    let e = env("t", "a", EnvelopePayload::Event { name: big, body: serde_json::Value::Null });
    assert!(handle.publish(Topic::new("t"), e, &key).is_err());
    bus.shutdown().await;
}

#[tokio::test]
async fn request_response_roundtrip() {
    let (bus, handle) = MessageBus::start(MessageBusConfig::default()).await.unwrap();
    let key = signing::generate_signing_key();
    handle.register_verifier("client", key.verifying_key());

    // subscribe FIRST (dispatch dead-letters messages with no subscribers)
    let mut rx = handle.subscribe(Topic::new("svc"));
    let h2 = handle.clone();
    let k2 = key.clone();
    let resp_task = tokio::spawn(async move {
        while let Ok(e) = rx.recv().await {
            if let EnvelopePayload::Request { method, .. } = &e.payload {
                if method == "ping" {
                    let out = Envelope {
                        event_id: Uuid::new_v4(),
                        trace_id: e.trace_id,
                        span_id: Uuid::new_v4(),
                        parent_span_id: Some(e.event_id),
                        layer: Layer::Kernel,
                        component: "svc".into(),
                        topic: Topic::new("svc"),
                        payload: EnvelopePayload::Response { ok: true, body: serde_json::json!({"pong": true}) },
                        tenant_id: "default".into(),
                        timestamp: "1970-01-01T00:00:00Z".into(),
                        sender_id: "client".into(),
                        signature: vec![],
                    };
                    let _ = h2.publish(Topic::new("svc"), out, &k2);
                    break;
                }
            }
        }
    });
    let req = env("svc", "client", EnvelopePayload::Request { method: "ping".into(), args: serde_json::Value::Null });
    let resp = handle.request_response(Topic::new("svc"), req, &key).await.unwrap();
    match resp.payload {
        EnvelopePayload::Response { ok, body } => {
            assert!(ok);
            assert_eq!(body["pong"], serde_json::json!(true));
        }
        other => panic!("expected response, got {other:?}"),
    }
    resp_task.await.unwrap();
    bus.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_concurrent_publishers() {
    let (bus, handle) = MessageBus::start(MessageBusConfig { per_topic_buffer: 4096, ..Default::default() }).await.unwrap();
    let key = signing::generate_signing_key();
    handle.register_verifier("a", key.verifying_key());
    let mut rx = handle.subscribe(Topic::new("flood"));
    let h = handle.clone();
    let k = key.clone();
    let producers: Vec<_> = (0..4).map(|_| {
        let h = h.clone();
        let k = k.clone();
        tokio::spawn(async move {
            for i in 0..250 {
                let e = env("flood", "a", EnvelopePayload::Event { name: format!("e{i}"), body: serde_json::json!({"i": i}) });
                loop {
                    match h.publish(Topic::new("flood"), e.clone(), &k) {
                        Ok(()) => break,
                        Err(_) => tokio::time::sleep(std::time::Duration::from_micros(50)).await,
                    }
                }
            }
        })
    }).collect();
    let mut received = 0usize;
    while received < 1000 {
        match tokio::time::timeout(std::time::Duration::from_secs(10), rx.recv()).await {
            Ok(Ok(_)) => received += 1,
            Ok(Err(_)) => break,
            Err(_) => panic!("timeout waiting for messages (got {received})"),
        }
    }
    for p in producers { let _ = p.await; }
    assert_eq!(received, 1000);
    bus.shutdown().await;
}
