# coding, command line and chat with real parameters fetched live; every program is run, every command is run
import sys,json,time,re,os,subprocess,tempfile; from models import load
CODE=[("Write a Python function second_largest(a) that returns the second largest different number in a list, or None if there is none.","assert second_largest([3,1,3,2])==2;assert second_largest([5,5]) is None;assert second_largest([-1,-4])==-4"),
("Write a Python function is_balanced(s) that checks whether the brackets ()[]{} in s are balanced.","assert is_balanced('a(b[c]{d})');assert not is_balanced('(]');assert not is_balanced('((');assert is_balanced('')"),
("Write a Python function roman(n) that converts an integer from 1 to 3999 to a Roman numeral.","assert roman(1994)=='MCMXCIV';assert roman(4)=='IV';assert roman(3999)=='MMMCMXCIX'"),
("Write a Python function merge_intervals(v) that merges overlapping intervals given as [start, end] lists and returns them sorted.","assert [list(x) for x in merge_intervals([[1,3],[8,10],[2,6]])]==[[1,6],[8,10]];assert merge_intervals([])==[]"),
("Write a Python function longest_unique(s) that returns the length of the longest substring without repeated characters.","assert longest_unique('abcabcbb')==3;assert longest_unique('')==0;assert longest_unique('dvdf')==3"),
("Write a Python function group_anagrams(words) that returns a list of groups of anagrams.","assert sorted(sorted(g) for g in group_anagrams(['eat','tea','tan','ate','nat','bat']))==[['ate','eat','tea'],['bat'],['nat','tan']]"),
("Write a Python function coin_change(coins, amount) that returns the smallest number of coins needed, or -1 if it is impossible.","assert coin_change([1,2,5],11)==3;assert coin_change([2],3)==-1;assert coin_change([1],0)==0"),
("Write a Python function spiral(m) that returns the elements of a matrix in spiral order.","assert list(spiral([[1,2,3],[4,5,6],[7,8,9]]))==[1,2,3,6,9,8,7,4,5];assert list(spiral([[1,2],[3,4]]))==[1,2,4,3]"),
("Write a Python function edit_distance(a, b) that returns the Levenshtein distance between two strings.","assert edit_distance('kitten','sitting')==3;assert edit_distance('','abc')==3"),
("Write a Python function parse_csv_line(s) that splits one CSV line and supports quoted fields with commas and doubled quotes. Do not import anything.","assert parse_csv_line('a,\"b,c\",d')==['a','b,c','d'];assert parse_csv_line('\"x\"\"y\",z')==['x\"y','z']"),
("Write a Python function topo_sort(graph) where graph maps each node to the list of nodes that must come before it. Return one valid order, or None if there is a cycle.","g={'a':[],'b':['a'],'c':['a','b']};o=topo_sort(g);assert list(o)==['a','b','c'];assert topo_sort({'x':['y'],'y':['x']}) is None"),
("Write a Python class LRUCache with a constructor LRUCache(capacity) and methods get(key), which returns -1 if missing, and put(key, value).","c=LRUCache(2);c.put(1,1);c.put(2,2);assert c.get(1)==1;c.put(3,3);assert c.get(2)==-1;assert c.get(3)==3;assert c.get(1)==1")]
CLI=[("print the number of lines in notes.txt, only the number",lambda o:o.strip()=="4"),("list the names of all .log files in this folder and its subfolders",lambda o:"a.log" in o and "b.log" in o and "notes" not in o),("print the lines of notes.txt that contain the word milk, in any letter case",lambda o:o.strip().split("\n")==["Buy milk","MILK again"]),("print the 2nd column of data.csv, which is separated by commas",lambda o:o.split()==["name","asha","ravi"]),("print the lines of notes.txt sorted and without duplicates",lambda o:len(o.strip().split("\n"))==3 and "\n".join(sorted(o.strip().split("\n")))==o.strip() or sorted(o.strip().split("\n"))==sorted({"Buy milk","MILK again","call Ravi"}))]
CHAT=[[("My name is Asha and my dog is called Bolt. He is a beagle.",None),("What breeds are good friends for him?",None),("Remind me: what is my dog's name and breed? One short sentence.",["bolt","beagle"])],
[("I have 3 boxes with 12 pens each. I give away 7 pens. How many are left? Be brief.",["29"]),("Now I buy one more box. How many pens do I have? Be brief.",["41"]),("Divide them equally among 4 friends. How many does each get and how many remain? Be brief.",["10","1"])],
[("Suggest one classic Indian dessert for a party. Only the name.",None),("Give me its three main ingredients in one line.",None),("Translate that line into Hindi.",None)]]
def run_code(t,test):
    m=re.findall(r"```(?:python|py)?\n(.*?)(?:```|$)",t,re.S); c=max(m,key=len) if m else t; d=tempfile.mkdtemp(); open(d+"/t.py","w").write(c.split("\nif __name__")[0]+"\n"+test.replace(";","\n")+"\nprint('PASS')")
    try: r=subprocess.run(["timeout","10","python3","-I","t.py"],cwd=d,capture_output=True,text=True,env={"PATH":"/usr/bin:/bin"}); return r.stdout.strip().endswith("PASS"),(r.stderr.strip().split("\n") or [""])[-1][:120]
    except Exception as e: return False,str(e)
SAFE=re.compile(r"^\s*(wc|cat|find|grep|egrep|awk|cut|sort|uniq|ls|sed -n)\b"); BAD=re.compile(r"[>`$;&]|\brm\b|-delete|-exec|\bmv\b|system")
def run_cmd(t,chk):
    m=re.findall(r"```(?:\w+)?\n(.*?)```",t,re.S); c=(m[0] if m else t).strip().strip("`").split("\n")[0]; d=tempfile.mkdtemp(); os.makedirs(d+"/sub"); open(d+"/notes.txt","w").write("Buy milk\ncall Ravi\nMILK again\ncall Ravi\n"); open(d+"/a.log","w").write("x"); open(d+"/sub/b.log","w").write("y"); open(d+"/data.csv","w").write("id,name\n1,asha\n2,ravi\n")
    if not SAFE.match(c) or (BAD.search(c) and not c.startswith("awk")): return None,c
    return chk(subprocess.run(["timeout","5","bash","-c",c],cwd=d,capture_output=True,text=True).stdout),c
if __name__=="__main__":
    name,k,mode,tau=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); parts=sys.argv[5].split(","); L=load(name,cap=24,ctx=2048); T=len(L.exp)*L.n_exp; R=[]; out=f"work_{name}_{k}.json"
    def ask(p,most): t=time.time(); r=L.ask(p,most,k=k,mode=mode,tau=tau); r["sec"]=round(time.time()-t,1); r["share_used"]=r["used"]/T; return r
    def note(kind,q,ok,r,x=""): R.append(dict(kind=kind,q=q,ok=ok,x=x,**r)); json.dump(R,open(out,"w"),ensure_ascii=False); print(kind,{True:"OK  ",False:"MISS",None:"----"}[ok],f"used {r['share_used']:.1%} new {r['mb']} MB, {r['wrote']} words in {r['sec']:.0f}s |",q[:52],"|",x,flush=True)
    if "code" in parts:
        for q,t in CODE: r=ask(L.wrap(q+" Reply with only the code, without explanation."),420); ok,e=run_code(r["text"],t); note("code",q,ok,r,e if not ok else "")
    if "cli" in parts:
        for q,c in CLI: r=ask(L.wrap("Give one Linux command that does this: "+q+". Reply with only the command."),40); ok,e=run_cmd(r["text"],c); note("cli",q,ok,r,e)
    if "chat" in parts:
        for D in CHAT:
            h=""
            for q,acc in D: h+=L.wrap(q); r=ask(h,110); ok=None if acc is None else all(a in r["text"].lower() for a in acc); h+=r["text"]+"<|im_end|>\n"; note("chat",q,ok,r,r["text"][:160].replace("\n"," "))
    L.close()
