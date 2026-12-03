# A native C++17 program described in English.
# `--run` compiles it here with a free toolchain (g++/clang++) and executes
# the binary for 2 simulated seconds: the tank drains 1 unit per second and
# logs "ok" while its level stays between 20 and 80.
:name drain
use cpp
create a cpp object called tank with level 50
every 1 second, decrease level of tank by 1
when level of tank is between 20 and 80, log ok
when level of tank is below 21, print 'tank is almost empty'
build and run it
