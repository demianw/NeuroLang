#!/bin/zsh
# Runs one CPU-heavy command without a model (engine check, replays) in its turn of the shared queue of the Mac
# (/private/tmp/nmethods-heavy.queue and its lock; at most 4 workers), niced.   zsh lucha/h2l_heavy.sh LABEL CMD...
Q=/private/tmp/nmethods-heavy.queue; L=/private/tmp/nmethods-heavy.lock
LABEL=$1; shift
echo "icml-hard2 $$ $LABEL, 1 worker" >> $Q
while true; do
  first=$(awk '{print $2}' $Q | while read p; do kill -0 $p 2>/dev/null && { echo $p; break; }; done)
  holder=$(awk '/^pid/{print $2}' $L 2>/dev/null)
  [[ $first == $$ ]] && { [[ -z $holder ]] || ! kill -0 $holder 2>/dev/null; } && break
  sleep 10
done
printf "purpose icml-hard2 %s, 1 worker\npid %s\n" "$LABEL" $$ > $L
echo "turn taken $(date '+%F %T')"
nice -n 10 "$@"; rc=$?
rm -f $L; grep -v " $$ " $Q > $Q.tmp.$$; cat $Q.tmp.$$ > $Q; rm -f $Q.tmp.$$
echo "turn released $(date '+%F %T'), exit $rc"
exit $rc
