"""NLCL's unit suite.

An __init__.py is deliberate: it makes the directory a package, so
`python -m unittest discover -s tests -t .` works from the project root
(the command nlcl.agent.run_tests uses for the self-repair gate).
"""
