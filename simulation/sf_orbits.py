"""Write kineis.tle from a file of two-line element sets, with or without name lines, downloaded from Space-Track.org or CelesTrak.
Usage: python sf_orbits.py FILE             takes the element sets of the paper, whose epochs are in kineis_epochs.csv
       python sf_orbits.py FILE --latest    takes the latest element set of each satellite; the results then differ from the paper"""
import csv, sys
def main(path,latest):
    x=[l.strip() for l in open(path) if l.strip()]; sets={}
    for a,b in zip(x,x[1:]):
        if a.startswith("1 ") and b.startswith("2 "): sets.setdefault(int(a[2:7]),{})[a[18:32].strip()]=(a,b)
    out=[]; missing=[]
    for r in csv.DictReader(open("kineis_epochs.csv")):
        s=sets.get(int(r["catalogue_number"]),{}); e=max(s,default=None) if latest else r["tle_epoch"]
        if e in s: out+=[r["satellite"],*s[e]]
        else: missing.append("%s (%s, epoch %s)"%(r["satellite"],r["catalogue_number"],"any" if latest else r["epoch_utc"]))
    if missing: sys.exit("Not in %s: %s. Nothing was written."%(path,", ".join(missing)))
    with open("kineis.tle","w") as f: f.write("\n".join(out)+"\n")
    print("kineis.tle written with %d satellites"%(len(out)//3))
if __name__=="__main__":
    a=[v for v in sys.argv[1:] if v!="--latest"]
    if len(a)!=1: sys.exit(__doc__)
    main(a[0],"--latest" in sys.argv)
