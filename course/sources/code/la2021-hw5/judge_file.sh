N=$1
HELLO="$2"
DATA1="$(mktemp)"
DATA2="$(mktemp)"
wget -q -O "${DATA1}" https://gist.github.com/jeffeuxMartin/ba8e22149cd0055c05b65900353d9004/raw/a8f1fc10dda979315c8919c2e92b2af2d712c2a9/test.csv?q=aeighpeiawfjpaowiejf
wget -q -O "${DATA2}" https://gist.github.com/jeffeuxMartin/ba8e22149cd0055c05b65900353d9004/raw/a8f1fc10dda979315c8919c2e92b2af2d712c2a9/server.2.py?q=aeighfifq3ijwfeoijqwpioe
python "${DATA2}" ${N} "${HELLO}" "${DATA1}"
rm -f "${DATA1}"
rm -f "${DATA2}"
