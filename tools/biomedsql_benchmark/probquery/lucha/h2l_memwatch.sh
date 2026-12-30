#!/bin/zsh
# PROTOCOL_HARD2_V2.md: every 30 s, the resident memory of every process below the lanes of this experiment (the pids in
# $B/lanes/*.pid); one above 18 GB, or the free memory of the machine under 8 GB, writes $B/MEMSTOP and ends all lanes
# (the limits set for the shared Mac). Log: /private/tmp/nl-hard2-logs/mem.log
B=/private/tmp/nl_hard2_run; LIMIT_KB=$((18*1024*1024)); FREE_MIN_PCT=12   # 12% of 64 GB = 7.7 GB
while true; do
  lanes=($(cat $B/lanes/*.pid 2>/dev/null))
  if (( ${#lanes} )); then
    out=$(ps -A -o pid=,ppid=,rss= | python3 -c "
import sys
rows=[tuple(map(int,l.split())) for l in sys.stdin if l.strip()]
kids={}
for p,pp,r in rows: kids.setdefault(pp,[]).append(p)
rss={p:r for p,_,r in rows}
todo=[int(x) for x in sys.argv[1:]]; tree=[]
while todo:
    p=todo.pop(); tree.append(p); todo+=kids.get(p,[])
top=max(tree,key=lambda p:rss.get(p,0))
print(top, rss.get(top,0), sum(rss.get(p,0) for p in tree))" $lanes)
    read top kb total <<< "$out"
    free=$(memory_pressure 2>/dev/null | awk '/free percentage/{gsub("%","",$5); print $5}')
    echo "$(date '+%F %T') largest pid $top ${kb} kB; all lanes ${total} kB; free ${free}%" >> /private/tmp/nl-hard2-logs/mem.log
    if (( kb > LIMIT_KB )) || [[ -n $free && $free -lt $FREE_MIN_PCT ]]; then
      echo "pid $top at $kb kB (limit 18 GB), machine free ${free}% (limit ${FREE_MIN_PCT}%), $(date '+%F %T')" > $B/MEMSTOP
      ps -o pid,rss,command -p $top >> $B/MEMSTOP
      $B/bin/scancel; exit 0
    fi
  fi
  sleep 30
done
