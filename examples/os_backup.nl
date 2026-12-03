# Operating-system scripts written in plain English, generated for every platform.
# Output: one script per target - bash (.sh), zsh (.zsh), POSIX sh (.posix.sh),
#         PowerShell (.ps1), Windows cmd (.cmd) - plus scripts/README.md
#         (steps, risks, what was understood). `--run` syntax-checks the POSIX
#         scripts here for free.
# This script is self-contained: its first steps create the sample files it
# later backs up, so running it really works on any machine (nothing external
# is needed). Destructive steps ask for confirmation when you run the real
# thing; ASSUME_YES=1 skips the question:
#   ASSUME_YES=1 bash backup.sh                 (Linux/macOS)
#   $env:ASSUME_YES='1'; .\backup.ps1           (Windows PowerShell)
:name backup
use os
create an os script called backup with description "self-contained backup demo: creates its sample files, then copies, moves and deletes them" and steps "make a file called notes.txt with 'TODO water the plants and buy seeds' then make a file called old.txt with 'last years notes' then make a file called temp.txt with 'scratch data' then make a folder called backup then copy notes.txt into backup then move old.txt into backup then delete temp.txt then list the files of backup then count the files of backup then show the first 5 lines of backup/notes.txt"
build and run it
