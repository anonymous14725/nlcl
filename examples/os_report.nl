# A read-only OS script: reporting about a project, touching nothing that was
# not created by the script itself. It builds a tiny sample project first, so
# it runs anywhere; the reporting steps are all read-only and never ask for
# confirmation:
#   ASSUME_YES=1 bash report.sh                 (Linux/macOS)
#   $env:ASSUME_YES='1'; .\report.ps1           (Windows PowerShell)
:name report
use os
create an os script called report with description "self-contained project report: builds a small sample project, then reports on it" and steps "make a folder called project then make a file called notes.txt with 'TODO fix the parser and add more tests' then append 'TODO write the README' to notes.txt then make a file called names.txt with 'mara' then append 'avian' to names.txt then append 'zoe' to names.txt then copy notes.txt into project then copy names.txt into project then count the files of the project then show the disk usage of the project then count the lines of project/notes.txt then search for TODO in project/notes.txt then show the first 5 lines of project/notes.txt then sort the lines of project/names.txt"
build and run it
