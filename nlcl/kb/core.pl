% =====================================================================
% NLCL semantic knowledge base - core rules (standard Prolog).
% Loaded by nlcl/knowledge.py into the embedded engine; also loadable in
% SWI-Prolog after `:kb export` (which adds the facts below as clauses).
%
% Facts asserted at start-up from the Python side:
%   atomic(Word, Token).              core lexicon (tokens.py)
%   kind_of(Kind, Domain, Strength).  ontology from the modules: 2 = kind, 1 = keyword
%   alias(Word, Domain).              words that name a domain
% Learned facts (learned.pl, written by the trainer / by confirmations):
%   rewrite(FromWords, ToWords, Support).   learned meaning: [get,rid,of] -> [delete]
%   reliability(Key, Successes, Failures).  evidence for a token / frame / intent
%   param(Name, Value).                     parameters of the sentence-weighting model
%   learned_module(Name, Language, Ext).    modules discovered at run time
% =====================================================================

:- dynamic rewrite/3.
:- dynamic reliability/3.
:- dynamic param/2.
:- dynamic learned_module/3.

% ---------------------------------------------------------------- domains
domain_candidates(Kind, Ds) :- findall(D, kind_of(Kind, D, 2), L), L \= [], !, sort(L, Ds).
domain_candidates(Kind, Ds) :- findall(D, kind_of(Kind, D, 1), L), sort(L, Ds).
unambiguous_domain(Kind, D) :- domain_candidates(Kind, [D]).
ambiguous_kind(Kind) :- domain_candidates(Kind, [_, _ | _]).

% ---------------------------------------------------------------- reliability
% Beta(1,1) posterior mean of the evidence collected for a key.
reliable(Key, P) :- reliability(Key, S, F), !, P is (S + 1) / (S + F + 2).
reliable(Key, P) :- prior(Key, P), !.
reliable(_, 0.75).

prior(token(_), 0.9).
prior(frame(_), 0.85).
prior(rewrite(_), 0.7).
prior(intent(_), 0.85).

% a learned rewrite may not turn a core word into a different core meaning
conflict(From, To) :- rewrite([From], [To], _), atomic(From, T1), atomic(To, T2), T1 \== T2.

% ---------------------------------------------------------------- terminal: meaning of intents
% shell_intent(Intent, SafetyClass, Description).
shell_intent(list_files,   read,    'list files or folders').
shell_intent(count_files,  read,    'count files').
shell_intent(show_file,    read,    'print a file (or its first / last lines)').
shell_intent(count_lines,  read,    'count the lines of a file').
shell_intent(search_text,  read,    'find text inside files').
shell_intent(find_large,   read,    'find files larger than a size').
shell_intent(disk_usage,   read,    'size of a folder').
shell_intent(sort_lines,   read,    'print the lines of a file sorted').
shell_intent(current_dir,  read,    'print the working folder').
shell_intent(make_dir,     create,  'create a folder').
shell_intent(make_file,    create,  'create a file, optionally with text').
shell_intent(append_text,  modify,  'add a line to the end of a file').
shell_intent(copy,         create,  'copy files or folders').
shell_intent(archive,      create,  'pack files into a zip archive').
shell_intent(move,         modify,  'move or rename files').
shell_intent(replace_text, modify,  'replace text inside a file').
shell_intent(delete,       destroy, 'delete files or folders').
% operating-system intents (nlcl/oscmd.py): processes, services and downloads are previewed, never run by NLCL
shell_intent(whoami,          read,    'show the current user').
shell_intent(hostname,        read,    'show the computer name').
shell_intent(os_version,      read,    'show the operating system version').
shell_intent(uptime,          read,    'show how long the machine has been running').
shell_intent(date_time,       read,    'show the current date and time').
shell_intent(env_get,         read,    'print an environment variable').
shell_intent(path_show,       read,    'show the program search path').
shell_intent(disk_free,       read,    'show free disk space').
shell_intent(memory_usage,    read,    'show memory usage').
shell_intent(cpu_info,        read,    'show the processor and core count').
shell_intent(list_processes,  read,    'list the busiest processes').
shell_intent(find_process,    read,    'find a running process by name').
shell_intent(ping,            read,    'check that a host answers').
shell_intent(dns_lookup,      read,    'look up the address of a host name').
shell_intent(show_ip,         read,    'show this machine IP addresses').
shell_intent(listening_ports, read,    'show listening ports').
shell_intent(service_status,  read,    'show the status of a service').
shell_intent(unique_lines,    read,    'print the distinct lines of a file').
shell_intent(word_count,      read,    'count the words of a file').
shell_intent(extract,         create,  'unpack a zip or tar archive').
shell_intent(env_set,         modify,  'set an environment variable (script / session only)').
shell_intent(download,        modify,  'download a file from the web').
shell_intent(make_executable, modify,  'make a file executable').
shell_intent(kill_process,    destroy, 'stop a process by name or id').
shell_intent(service_start,   destroy, 'start a service').
shell_intent(service_stop,    destroy, 'stop a service').
shell_intent(service_restart, destroy, 'restart a service').

changes_files(I) :- shell_intent(I, S, _), S \== read.
needs_confirmation(I) :- shell_intent(I, S, _), memberchk(S, [modify, destroy]).

% paths a destructive command may never touch
protected_path('/'). protected_path('~'). protected_path('.'). protected_path('..').
protected_path('*'). protected_path('.git'). protected_path('C:/'). protected_path('C:\\').
forbidden(I, P) :- shell_intent(I, destroy, _), protected_path(P).
forbidden(I, P) :- shell_intent(I, destroy, _), sub_atom(P, 0, _, _, '.git/').

% ---------------------------------------------------------------- terminal: words for file types
file_type(python,     ['*.py']).
file_type(py,         ['*.py']).
file_type(javascript, ['*.js']).
file_type(js,         ['*.js']).
file_type(typescript, ['*.ts']).
file_type(text,       ['*.txt']).
file_type(txt,        ['*.txt']).
file_type(markdown,   ['*.md']).
file_type(md,         ['*.md']).
file_type(json,       ['*.json']).
file_type(csv,        ['*.csv']).
file_type(log,        ['*.log']).
file_type(temporary,  ['*.tmp']).
file_type(temp,       ['*.tmp']).
file_type(tmp,        ['*.tmp']).
file_type(backup,     ['*.bak']).
file_type(bak,        ['*.bak']).
file_type(html,       ['*.html']).
file_type(css,        ['*.css']).
file_type(c,          ['*.c']).
file_type(cpp,        ['*.cpp']).
file_type(header,     ['*.h']).
file_type(java,       ['*.java']).
file_type(rust,       ['*.rs']).
file_type(go,         ['*.go']).
file_type(shell,      ['*.sh']).
file_type(yaml,       ['*.yml']).
file_type(xml,        ['*.xml']).
file_type(pdf,        ['*.pdf']).
file_type(zip,        ['*.zip']).
file_type(image,      ['*.png', '*.jpg', '*.jpeg', '*.gif']).
file_type(picture,    ['*.png', '*.jpg', '*.jpeg', '*.gif']).
file_type(photo,      ['*.png', '*.jpg', '*.jpeg', '*.gif']).
file_type(verilog,    ['*.v']).
file_type(arduino,    ['*.ino']).

% ---------------------------------------------------------------- module discovery
% language(Name, Extension, RunHint) - targets the system can grow a module for
language(rust,       '.rs',    'cargo run / rustc main.rs').
language(go,         '.go',    'go run .').
language(java,       '.java',  'javac *.java && java Main').
language(kotlin,     '.kt',    'kotlinc *.kt -include-runtime -d app.jar').
language(csharp,     '.cs',    'dotnet run').
language(typescript, '.ts',    'npx tsc && node main.js').
language(javascript, '.js',    'node main.js').
language(ruby,       '.rb',    'ruby main.rb').
language(php,        '.php',   'php main.php').
language(lua,        '.lua',   'lua main.lua').
language(swift,      '.swift', 'swift main.swift').
language(dart,       '.dart',  'dart run').
language(julia,      '.jl',    'julia main.jl').
language(r,          '.R',     'Rscript main.R').
language(haskell,    '.hs',    'runghc Main.hs').
language(scala,      '.scala', 'scala main.scala').
language(elixir,     '.ex',    'elixir main.ex').
language(zig,        '.zig',   'zig run main.zig').
language(prolog,     '.pl',    'swipl main.pl').
language(sql,        '.sql',   'sqlite3 app.db < schema.sql').
language(bash,       '.sh',    'bash main.sh').
language(powershell, '.ps1',   'powershell -File main.ps1').
language(matlab,     '.m',     'octave main.m').

discoverable(Name) :- language(Name, _, _), \+ learned_module(Name, _, _).

% ---------------------------------------------------------------- reviewed synonyms
% synonym(FromWords, ToWords, Support): fixed, human-reviewed rewrites (not learned)
synonym([fsm],           [state, machine], 1).
synonym([finite, state, machine], [state, machine], 1).
synonym([microcontroller], [esp32], 1).

% ---------------------------------------------------------------- fuzzy meanings (nlcl/fuzzy.py)
% vague(Word, Property, Term): Term is low | medium | high; Property any = the property named in the sentence
vague(fast,     speed,      high).  vague(quick,    speed,      high).
vague(speedy,   speed,      high).  vague(rapid,    speed,      high).
vague(slow,     speed,      low).   vague(sluggish, speed,      low).
vague(bright,   brightness, high).  vague(brilliant, brightness, high).
vague(dim,      brightness, low).   vague(dark,     brightness, low).
vague(strong,   power,      high).  vague(weak,     power,      low).
vague(big,      size,       high).  vague(large,    size,       high).
vague(huge,     size,       high).  vague(small,    size,       low).
vague(tiny,     size,       low). 
vague(hot,      temperature, high). vague(warm,     temperature, medium).
vague(cold,     temperature, low).  vague(cool,     temperature, low).
vague(loud,     volume,     high).  vague(quiet,    volume,     low).
vague(high,     any,        high).  vague(low,      any,        low).
vague(medium,   any,        medium).

% comparative(Word, Property, Direction)
comparative(faster,   speed,      up).    comparative(quicker,  speed,      up).
comparative(slower,   speed,      down).
comparative(brighter, brightness, up).    comparative(dimmer,   brightness, down).
comparative(darker,   brightness, down).
comparative(stronger, power,      up).    comparative(weaker,   power,      down).
comparative(bigger,   size,       up).    comparative(larger,   size,       up).
comparative(smaller,  size,       down).
comparative(hotter,   temperature, up).   comparative(warmer,   temperature, up).
comparative(colder,   temperature, down). comparative(cooler,   temperature, down).
comparative(louder,   volume,     up).    comparative(quieter,  volume,     down).
comparative(higher,   any,        up).    comparative(lower,    any,        down).

% hedge(Word, Exponent): >1 concentrates the fuzzy set (very), <1 dilates it (somewhat)
hedge(very, 2.0).     hedge(really, 2.0).   hedge(super, 3.0).     hedge(extremely, 3.0).
hedge(incredibly, 3.0). hedge(quite, 1.5).  hedge(pretty, 1.5).    hedge(fairly, 0.75).
hedge(somewhat, 0.5). hedge(rather, 0.75).  hedge(slightly, 0.5).  hedge(kind_of, 0.5).
hedge(a_bit, 0.5).    hedge(a_little, 0.5).

% amount(Word, Share): relative change as a share of the property's range
amount(default, 0.2).  amount(a_bit, 0.1).  amount(a_little, 0.1). amount(slightly, 0.1).
amount(somewhat, 0.15). amount(much, 0.4).  amount(a_lot, 0.4).    amount(way, 0.5). amount(far, 0.5).

% range_for(Kind, Domain, Property, Low, High): the first matching clause wins (specific before generic)
range_for(car,   _,    speed, 0, 200).
range_for(robot, _,    speed, 0, 5).
range_for(_,     game, speed, 0, 20).
range_for(_,     _,    speed, 0, 100).
range_for(_,     _,    brightness, 0, 255).
range_for(_,     _,    health, 0, 100).
range_for(_,     _,    power, 0, 100).
range_for(_,     _,    size, 0, 100).
range_for(_,     _,    volume, 0, 100).
range_for(_,     _,    temperature, 0, 100).
