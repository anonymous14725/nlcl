# A pure-Python system described in English: a signal that switches from red to
# green after 2 seconds, and a counter that reacts the moment it changes.
# `--run` executes it locally in simulation - no compiler, no install, standard
# library only. Final state after 3 s: signal green, counter 1.
:name signal
use python
create a service called light with state "red"
create a service called log with count 0
every 2 seconds, if state of light is red, set state of light to green
when state of light changes, increase count of log by 1
build and run it
