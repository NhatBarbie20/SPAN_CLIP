#!/bin/bash
# usage: build.sh <job.py> <out_dir> [PART]   -> out_dir/run.py = heads.py + job (PART substituted)
set -e
d=$(dirname "$0"); mkdir -p "$2"
{ cat "$d/heads.py"; if [ -n "$3" ]; then sed "s/^PART = \"A1\"/PART = \"$3\"/" "$d/$1"; else cat "$d/$1"; fi; } > "$2/run.py"
python -c "import ast,sys;ast.parse(open(sys.argv[1],encoding='utf-8').read())" "$2/run.py" && echo "built $2/run.py"
