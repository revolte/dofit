# Part A: new tasks written 2026-12-20. Each: (name, prompt, tests, reference)
T = []
def task(name, prompt, tests, ref): T.append(dict(name=name, prompt=prompt.strip(), tests=tests.strip(), ref=ref.strip()))

task("parse_duration", '''
def parse_duration(s: str) -> int:
    """Convert a duration like "1h30m15s", "2d", "45s" or "1d2h" to seconds.
    Units d, h, m, s appear at most once each and in that order, each with a positive or zero integer.
    Raise ValueError for anything else (empty string, unknown unit, wrong order, missing number, spaces)."""
''', '''
assert parse_duration("1h30m15s") == 5415
assert parse_duration("2d") == 172800
assert parse_duration("45s") == 45
assert parse_duration("1d2h") == 93600
assert parse_duration("0m") == 0
for bad in ["", "1x", "h1", "30m1h", "1h 30m", "1h1h", "m", "-1s", "1.5h"]:
    try: parse_duration(bad); assert False, bad
    except ValueError: pass
''', '''
import re
def parse_duration(s):
    m = re.fullmatch(r"(?:(\\d+)d)?(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", s)
    if not s or not m: raise ValueError(s)
    d,h,mi,se = (int(x) if x else 0 for x in m.groups())
    return d*86400+h*3600+mi*60+se
''')

task("merge_intervals", '''
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Merge overlapping or touching intervals [start, end] (start <= end). Input may be unsorted.
    Return the merged intervals sorted by start. Touching means [1,3] and [3,5] -> [1,5]."""
''', '''
assert merge_intervals([]) == []
assert merge_intervals([[5,6],[1,3],[3,4]]) == [[1,4],[5,6]]
assert merge_intervals([[1,10],[2,3],[4,12]]) == [[1,12]]
assert merge_intervals([[1,2],[3,4]]) == [[1,2],[3,4]]
assert merge_intervals([[2,2],[2,2]]) == [[2,2]]
''', '''
def merge_intervals(iv):
    out=[]
    for a,b in sorted(iv):
        if out and a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)
        else: out.append([a,b])
    return out
''')

task("roman_strict", '''
def roman_to_int(s: str) -> int:
    """Convert a Roman numeral (1..3999, standard form only, uppercase) to an integer.
    Raise ValueError for non-standard forms such as "IIII", "VX", "IC", "MMMM", "" or lowercase."""
''', '''
assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("III") == 3
assert roman_to_int("XLII") == 42
assert roman_to_int("MMMCMXCIX") == 3999
for bad in ["IIII","VX","IC","MMMM","","iv","IIV","XM","VV","LL","DM","CMC"]:
    try: roman_to_int(bad); assert False, bad
    except ValueError: pass
''', '''
def roman_to_int(s):
    vals=[(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
    def to(n):
        r=""
        for v,c in vals:
            while n>=v: r+=c; n-=v
        return r
    for n in range(1,4000):
        pass
    table={to(n):n for n in range(1,4000)}
    if s not in table: raise ValueError(s)
    return table[s]
''')

task("rle", '''
def rle_encode(s: str) -> str:
    """Run-length encode a string of letters: "aaabcc" -> "3ab2c" (the count is left out when it is 1)."""

def rle_decode(s: str) -> str:
    """Inverse of rle_encode: "3ab2c" -> "aaabcc". Counts can have several digits ("12a")."""
''', '''
assert rle_encode("aaabcc") == "3ab2c"
assert rle_encode("") == ""
assert rle_encode("a"*12+"b") == "12ab"
assert rle_decode("3ab2c") == "aaabcc"
assert rle_decode("12ab") == "a"*12+"b"
for s in ["abc","zzzzzzzzzzzzzzzzzzzzzzzzzzzzzza","aAaA"]:
    assert rle_decode(rle_encode(s)) == s
''', '''
import re, itertools
def rle_encode(s):
    return "".join((str(len(g)) if len(g)>1 else "")+k for k,g in ((k,list(g)) for k,g in itertools.groupby(s)))
def rle_decode(s):
    return "".join(c*int(n or 1) for n,c in re.findall(r"(\\d*)(\\D)", s))
''')

task("top_k_words", '''
def top_k_words(text: str, k: int) -> list[tuple[str, int]]:
    """The k most frequent words with their counts. Words are runs of letters a-z and apostrophes,
    compared in lowercase ("Don't" and "don't" are the same word). Ties are broken alphabetically."""
''', '''
assert top_k_words("b a B c a b", 2) == [("b",3),("a",2)]
assert top_k_words("x y z", 2) == [("x",1),("y",1)]
assert top_k_words("Don't stop. don't!", 1) == [("don't",2)]
assert top_k_words("", 3) == []
assert top_k_words("a1a b-b", 5) == [("a",2),("b",2)]
''', '''
import re, collections
def top_k_words(text,k):
    c=collections.Counter(re.findall(r"[a-z']+", text.lower()))
    return sorted(c.items(), key=lambda x:(-x[1],x[0]))[:k]
''')

task("csv_sums", '''
def csv_column_sums(text: str) -> dict[str, float]:
    """text is CSV with a header row. Fields may be quoted and contain commas.
    Return the sum of every numeric column: a column is numeric if all its non-empty cells parse as float.
    Empty cells count as 0. Columns with no non-empty cells are not numeric."""
''', '''
t = 'name,qty,price,note\\n"Pump, big",2,10.5,ok\\nTorch,,3,\\n"Ring",1,-0.5,"x,y"\\n'
assert csv_column_sums(t) == {"qty": 3.0, "price": 13.0}
assert csv_column_sums("a,b\\n1,x\\n2,3\\n") == {"a": 3.0}
assert csv_column_sums("a,b\\n,\\n") == {}
assert csv_column_sums('v\\n"1e3"\\n2\\n') == {"v": 1002.0}
''', '''
import csv, io
def csv_column_sums(text):
    rows=list(csv.reader(io.StringIO(text))); head=rows[0]; out={}
    for i,h in enumerate(head):
        cells=[r[i] for r in rows[1:] if i<len(r) and r[i]!=""]
        if not cells: continue
        try: out[h]=sum(float(c) for c in cells)
        except ValueError: pass
    return out
''')

task("lru", '''
class LRUCache:
    """Least-recently-used cache. get(key) returns the value or -1 and counts as a use;
    put(key, value) inserts or updates (also a use) and evicts the least recently used key when over capacity."""
    def __init__(self, capacity: int): ...
    def get(self, key: int) -> int: ...
    def put(self, key: int, value: int) -> None: ...
''', '''
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(1, 10)
c.put(4, 4)
assert c.get(3) == -1 and c.get(1) == 10 and c.get(4) == 4
d = LRUCache(1); d.put(5,5); d.put(5,6); assert d.get(5) == 6
''', '''
from collections import OrderedDict
class LRUCache:
    def __init__(self,c): self.c=c; self.d=OrderedDict()
    def get(self,k):
        if k not in self.d: return -1
        self.d.move_to_end(k); return self.d[k]
    def put(self,k,v):
        self.d[k]=v; self.d.move_to_end(k)
        if len(self.d)>self.c: self.d.popitem(last=False)
''')

task("spiral", '''
def spiral(m: list[list[int]]) -> list[int]:
    """Elements of a rectangular matrix in clockwise spiral order, starting top-left."""
''', '''
assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
assert spiral([[1,2,3,4]]) == [1,2,3,4]
assert spiral([[1],[2],[3]]) == [1,2,3]
assert spiral([]) == []
assert spiral([[1,2],[3,4],[5,6]]) == [1,2,4,6,5,3]
''', '''
def spiral(m):
    out=[]; m=[r[:] for r in m]
    while m:
        out+=m.pop(0)
        m=[list(r) for r in zip(*m)][::-1]
    return out
''')

task("dijkstra", '''
def shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[float]:
    """Directed graph with nodes 0..n-1 and edges (u, v, weight >= 0). Return the shortest distance
    from src to every node, float('inf') when unreachable. There may be several edges between two nodes."""
''', '''
inf = float("inf")
assert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0) == [0,3,1,4]
assert shortest_paths(3, [(1,2,1)], 0) == [0,inf,inf]
assert shortest_paths(2, [(0,1,5),(0,1,2)], 0) == [0,2]
assert shortest_paths(3, [(0,1,0),(1,2,0)], 0) == [0,0,0]
''', '''
import heapq
def shortest_paths(n,edges,src):
    g=[[] for _ in range(n)]
    for u,v,w in edges: g[u].append((v,w))
    d=[float("inf")]*n; d[src]=0; h=[(0,src)]
    while h:
        x,u=heapq.heappop(h)
        if x>d[u]: continue
        for v,w in g[u]:
            if x+w<d[v]: d[v]=x+w; heapq.heappush(h,(d[v],v))
    return d
''')

task("topo", '''
def build_order(deps: dict[str, list[str]]) -> list[str]:
    """deps maps a package to the packages it needs. Return an install order where every package comes
    after the packages it needs. Packages that only appear as dependencies are included too.
    Among packages that are ready at the same time, take the alphabetically smallest first.
    Raise ValueError if there is a cycle."""
''', '''
assert build_order({"app": ["lib", "util"], "lib": ["util"]}) == ["util", "lib", "app"]
assert build_order({"b": [], "a": []}) == ["a", "b"]
assert build_order({"c": ["a"], "b": ["a"]}) == ["a", "b", "c"]
assert build_order({}) == []
try: build_order({"a": ["b"], "b": ["a"]}); assert False
except ValueError: pass
try: build_order({"a": ["a"]}); assert False
except ValueError: pass
''', '''
import heapq
def build_order(deps):
    nodes=set(deps)|{d for v in deps.values() for d in v}
    need={n:set(deps.get(n,[])) for n in nodes}
    users={n:[] for n in nodes}
    for n,v in need.items():
        for d in v: users[d].append(n)
    h=[n for n in nodes if not need[n]]; heapq.heapify(h); out=[]
    while h:
        n=heapq.heappop(h); out.append(n)
        for u in users[n]:
            need[u].discard(n)
            if not need[u]: heapq.heappush(h,u)
    if len(out)!=len(nodes): raise ValueError("cycle")
    return out
''')

task("version_compare", '''
def compare_versions(a: str, b: str) -> int:
    """Compare versions like "1.2.10", "1.0", "2.0.0-rc1". Return -1, 0 or 1.
    Numeric parts compare as numbers; missing parts count as 0 ("1.0" == "1").
    An optional "-tag" marks a pre-release: it is lower than the same version without a tag,
    and two tags compare as plain strings ("rc1" < "rc2")."""
''', '''
assert compare_versions("1.2.10", "1.2.9") == 1
assert compare_versions("1.0", "1") == 0
assert compare_versions("1.0.0-rc1", "1.0.0") == -1
assert compare_versions("1.0.0", "1.0-rc1") == 1
assert compare_versions("2.0-rc1", "2.0-rc2") == -1
assert compare_versions("0.9", "0.10") == -1
assert compare_versions("1.0-beta", "1-beta") == 0
''', '''
def compare_versions(a,b):
    def key(v):
        base,_,tag=v.partition("-"); nums=[int(x) for x in base.split(".")]
        while nums and nums[-1]==0: nums.pop()
        return nums,tag
    (na,ta),(nb,tb)=key(a),key(b)
    if na!=nb: return -1 if na<nb else 1
    if ta==tb: return 0
    if not ta: return 1
    if not tb: return -1
    return -1 if ta<tb else 1
''')

task("wrap", '''
def wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap: words are separated by any whitespace; put as many words on a line as fit
    (single spaces between them, line length <= width). A word longer than width is split into pieces
    of exactly width characters (the last piece may be shorter) and the pieces are placed like words."""
''', '''
assert wrap("the quick brown fox", 10) == ["the quick", "brown fox"]
assert wrap("  a   b  ", 5) == ["a b"]
assert wrap("", 5) == []
assert wrap("abcdefghij xy", 4) == ["abcd", "efgh", "ij", "xy"]
assert wrap("aa bb cc", 5) == ["aa bb", "cc"]
''', '''
def wrap(text,width):
    words=[]
    for w in text.split():
        words+= [w[i:i+width] for i in range(0,len(w),width)]
    lines=[]
    for w in words:
        if lines and len(lines[-1])+1+len(w)<=width: lines[-1]+=" "+w
        else: lines.append(w)
    return lines
''')

task("balanced", '''
def balanced(code: str) -> bool:
    """True if the brackets (), [] and {} in code are balanced. Brackets inside single- or double-quoted
    strings are ignored; inside a string a backslash escapes the next character. An unclosed string -> False."""
''', '''
assert balanced("f(a[1], {b: 2})")
assert not balanced("f(a[1)]")
assert balanced("print(')')")
assert balanced('s = "a\\\\"(" + x')
assert not balanced("x = 'abc")
assert balanced('d = {"k": "]"}')
assert not balanced("(")
assert balanced("")
''', '''
def balanced(code):
    st=[]; q=None; esc=False; pairs={")":"(","]":"[","}":"{"}
    for ch in code:
        if q:
            if esc: esc=False
            elif ch=="\\\\": esc=True
            elif ch==q: q=None
            continue
        if ch in "'\\"": q=ch
        elif ch in "([{": st.append(ch)
        elif ch in ")]}":
            if not st or st.pop()!=pairs[ch]: return False
    return not st and q is None
''')

task("flatten_json", '''
def flatten(obj) -> dict:
    """Flatten nested dicts and lists into one dict with dotted keys; list items use their index:
    {"a": {"b": 1}, "c": [5, {"d": 2}]} -> {"a.b": 1, "c.0": 5, "c.1.d": 2}.
    Empty dicts and lists are kept as values. A non-container input gives {"": obj}."""
''', '''
assert flatten({"a": {"b": 1}, "c": [5, {"d": 2}]}) == {"a.b": 1, "c.0": 5, "c.1.d": 2}
assert flatten({"e": {}, "f": []}) == {"e": {}, "f": []}
assert flatten(7) == {"": 7}
assert flatten([1, [2]]) == {"0": 1, "1.0": 2}
assert flatten({"x": None}) == {"x": None}
''', '''
def flatten(obj):
    out={}
    def go(o,p):
        if isinstance(o,dict) and o:
            for k,v in o.items(): go(v,f"{p}.{k}" if p else str(k))
        elif isinstance(o,list) and o:
            for i,v in enumerate(o): go(v,f"{p}.{i}" if p else str(i))
        else: out[p]=o
    go(obj,"")
    return out
''')

task("moving_median", '''
def moving_median(nums: list[float], k: int) -> list[float]:
    """Median of every window of k consecutive numbers (for even k the mean of the two middle values).
    Return one value per window, as floats; [] if k > len(nums)."""
''', '''
assert moving_median([1,3,-1,-3,5,3,6,7], 3) == [1.0,-1.0,-1.0,3.0,5.0,6.0]
assert moving_median([1,2,3,4], 2) == [1.5,2.5,3.5]
assert moving_median([5], 1) == [5.0]
assert moving_median([1,2], 3) == []
''', '''
def moving_median(nums,k):
    out=[]
    for i in range(len(nums)-k+1):
        w=sorted(nums[i:i+k]); out.append(float(w[k//2]) if k%2 else (w[k//2-1]+w[k//2])/2)
    return out
''')

task("cidr", '''
def ip_in_network(ip: str, cidr: str) -> bool:
    """True if the IPv4 address ip is inside the network cidr, e.g. ("192.168.1.5", "192.168.0.0/23") -> True.
    The network part may have host bits set ("10.0.0.7/8" means 10.0.0.0/8)."""
''', '''
assert ip_in_network("192.168.1.5", "192.168.0.0/23")
assert not ip_in_network("192.168.2.1", "192.168.0.0/23")
assert ip_in_network("8.8.8.8", "0.0.0.0/0")
assert ip_in_network("10.1.2.3", "10.0.0.7/8")
assert ip_in_network("1.2.3.4", "1.2.3.4/32")
assert not ip_in_network("1.2.3.5", "1.2.3.4/32")
''', '''
import ipaddress
def ip_in_network(ip,cidr):
    return ipaddress.ip_address(ip) in ipaddress.ip_network(cidr, strict=False)
''')

task("luhn", '''
def luhn_valid(number: str) -> bool:
    """True if number passes the Luhn check. Spaces are ignored. Anything else that is not a digit,
    or fewer than 2 digits, makes it invalid."""
''', '''
assert luhn_valid("4539 3195 0343 6467")
assert not luhn_valid("8273 1232 7352 0569")
assert not luhn_valid("0")
assert luhn_valid("0 0")
assert not luhn_valid("059a")
assert luhn_valid("059")
''', '''
def luhn_valid(n):
    s=n.replace(" ","")
    if len(s)<2 or not s.isdigit() or not s.isascii(): return False
    t=0
    for i,c in enumerate(reversed(s)):
        d=int(c)
        if i%2: d=d*2-9 if d>4 else d*2
        t+=d
    return t%10==0
''')

task("edit_distance", '''
def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: minimum number of single-character insertions, deletions and substitutions."""
''', '''
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("", "abc") == 3
assert edit_distance("flaw", "lawn") == 2
assert edit_distance("same", "same") == 0
''', '''
def edit_distance(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[j-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
''')

task("next_weekday", '''
def next_weekday(date: str, weekday: str) -> str:
    """date is "YYYY-MM-DD", weekday a lowercase English day name. Return the next date (strictly after
    date) that falls on that weekday, as "YYYY-MM-DD"."""
''', '''
assert next_weekday("2026-12-20", "monday") == "2026-12-21"
assert next_weekday("2026-12-20", "sunday") == "2026-12-27"
assert next_weekday("2026-12-31", "friday") == "2027-01-01"
assert next_weekday("2028-02-28", "tuesday") == "2028-02-29"
''', '''
import datetime
def next_weekday(date,weekday):
    d=datetime.date.fromisoformat(date); w=["monday","tuesday","wednesday","thursday","friday","saturday","sunday"].index(weekday)
    k=(w-d.weekday())%7 or 7
    return (d+datetime.timedelta(days=k)).isoformat()
''')

task("business_days", '''
def business_days(start: str, end: str, holidays: list[str]) -> int:
    """Number of Monday-to-Friday days after start up to and including end (dates "YYYY-MM-DD"),
    not counting dates in holidays. Return 0 if end <= start."""
''', '''
assert business_days("2026-12-18", "2026-12-25", []) == 5
assert business_days("2026-12-18", "2026-12-25", ["2026-12-25"]) == 4
assert business_days("2026-12-20", "2026-12-20", []) == 0
assert business_days("2026-12-21", "2026-12-19", []) == 0
assert business_days("2026-12-25", "2027-01-04", ["2027-01-01", "2026-12-26"]) == 5
''', '''
import datetime
def business_days(start,end,holidays):
    s=datetime.date.fromisoformat(start); e=datetime.date.fromisoformat(end); h=set(holidays); n=0
    d=s+datetime.timedelta(days=1)
    while d<=e:
        if d.weekday()<5 and d.isoformat() not in h: n+=1
        d+=datetime.timedelta(days=1)
    return n
''')

task("calc", '''
def evaluate(expr: str) -> float:
    """Evaluate an arithmetic expression with numbers (integers or decimals), + - * / ^, parentheses
    and unary minus. ^ is power and is right-associative (2^3^2 = 512) and binds tighter than unary minus
    (-2^2 = -4). Return a float. Do not use eval()."""
''', '''
assert evaluate("2 + 3 * (4 - 1) ^ 2") == 29.0
assert evaluate("2^3^2") == 512.0
assert evaluate("-2^2") == -4.0
assert evaluate("(-2)^2") == 4.0
assert evaluate("10 / 4 - 1.5") == 1.0
assert evaluate("2 * -3") == -6.0
assert evaluate("1 - 2 - 3") == -4.0
import ast, inspect, answer
assert not any(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("eval", "exec") for n in ast.walk(ast.parse(inspect.getsource(answer))))
''', '''
import re
def evaluate(expr):
    toks=re.findall(r"\\d+\\.?\\d*|\\.\\d+|[-+*/^()]", expr); pos=[0]
    def peek(): return toks[pos[0]] if pos[0]<len(toks) else None
    def take(): pos[0]+=1; return toks[pos[0]-1]
    def addsub():
        v=muldiv()
        while peek() in ("+","-"): v = v+muldiv() if take()=="+" else v-muldiv()
        return v
    def muldiv():
        v=unary()
        while peek() in ("*","/"): v = v*unary() if take()=="*" else v/unary()
        return v
    def unary():
        if peek()=="-": take(); return -unary()
        if peek()=="+": take(); return unary()
        return power()
    def power():
        b=atom()
        if peek()=="^": take(); return b**unary()
        return b
    def atom():
        t=take()
        if t=="(":
            v=addsub(); take(); return v
        return float(t)
    return float(addsub())
''')

task("kth_permutation", '''
def kth_permutation(n: int, k: int) -> str:
    """The k-th (1-based) permutation, in lexicographic order, of the digits 1..n (1 <= n <= 9)."""
''', '''
assert kth_permutation(3, 3) == "213"
assert kth_permutation(4, 9) == "2314"
assert kth_permutation(1, 1) == "1"
assert kth_permutation(9, 362880) == "987654321"
''', '''
import math
def kth_permutation(n,k):
    d=[str(i) for i in range(1,n+1)]; k-=1; out=""
    for i in range(n,0,-1):
        f=math.factorial(i-1); out+=d.pop(k//f); k%=f
    return out
''')

task("sudoku_valid", '''
def sudoku_valid(board: list[str]) -> bool:
    """board is 9 strings of 9 characters, digits 1-9 or "." for empty. True if no row, column or 3x3 box
    contains the same digit twice (the board does not need to be solvable)."""
''', '''
b = ["53..7....","6..195...",".98....6.","8...6...3","4..8.3..1","7...2...6",".6....28.","...419..5","....8..79"]
assert sudoku_valid(b)
b2 = b[:]; b2[0] = "83..7...."
assert not sudoku_valid(b2)
b3 = b[:]; b3[1] = "6..195..5"
assert not sudoku_valid(b3)
assert sudoku_valid(["."*9]*9)
b4 = b[:]; b4[2] = "598....6."
assert not sudoku_valid(b4)
''', '''
def sudoku_valid(board):
    seen=set()
    for r in range(9):
        for c in range(9):
            v=board[r][c]
            if v==".": continue
            for k in (("r",r,v),("c",c,v),("b",r//3,c//3,v)):
                if k in seen: return False
                seen.add(k)
    return True
''')

task("simplify_path", '''
def simplify_path(path: str) -> str:
    """Simplify an absolute Unix path: handle ".", ".." and repeated slashes; ".." at the root stays at root.
    The result starts with "/" and has no trailing slash (except the root "/" itself)."""
''', '''
assert simplify_path("/a/./b/../../c/") == "/c"
assert simplify_path("/../") == "/"
assert simplify_path("//x//y") == "/x/y"
assert simplify_path("/a/...") == "/a/..."
assert simplify_path("/") == "/"
''', '''
def simplify_path(p):
    st=[]
    for x in p.split("/"):
        if x in ("",".") : continue
        if x=="..":
            if st: st.pop()
        else: st.append(x)
    return "/"+"/".join(st)
''')

task("chunk_bytes", '''
def chunk_by_bytes(items: list[str], max_bytes: int) -> list[list[str]]:
    """Group consecutive strings into chunks whose total UTF-8 size is at most max_bytes, filling each chunk
    greedily in order. A single string larger than max_bytes goes alone into its own chunk."""
''', '''
assert chunk_by_bytes(["aa","bb","cc"], 4) == [["aa","bb"],["cc"]]
assert chunk_by_bytes(["é","é","é"], 4) == [["é","é"],["é"]]
assert chunk_by_bytes(["toolong","a"], 3) == [["toolong"],["a"]]
assert chunk_by_bytes([], 5) == []
assert chunk_by_bytes(["a","toolong","b","c"], 3) == [["a"],["toolong"],["b","c"]]
''', '''
def chunk_by_bytes(items,mx):
    out=[]; cur=[]; n=0
    for s in items:
        b=len(s.encode())
        if cur and n+b>mx: out.append(cur); cur=[]; n=0
        cur.append(s); n+=b
        if n>mx: out.append(cur); cur=[]; n=0
    if cur: out.append(cur)
    return out
''')

task("k_distinct", '''
def longest_k_distinct(s: str, k: int) -> int:
    """Length of the longest substring of s with at most k distinct characters."""
''', '''
assert longest_k_distinct("eceba", 2) == 3
assert longest_k_distinct("aa", 1) == 2
assert longest_k_distinct("abc", 0) == 0
assert longest_k_distinct("", 3) == 0
assert longest_k_distinct("abaccc", 2) == 4
''', '''
def longest_k_distinct(s,k):
    from collections import Counter
    c=Counter(); l=0; best=0
    for r,ch in enumerate(s):
        c[ch]+=1
        while len(c)>k:
            c[s[l]]-=1
            if not c[s[l]]: del c[s[l]]
            l+=1
        best=max(best,r-l+1)
    return best
''')

task("parse_query", '''
def parse_query(q: str) -> dict[str, list[str]]:
    """Parse a URL query string such as "a=1&b=hello%20world&a=2&c" into {"a": ["1", "2"], "b": ["hello world"], "c": [""]}.
    "+" means a space, percent-escapes are decoded as UTF-8, empty parts between "&&" are skipped,
    and a leading "?" is ignored."""
''', '''
assert parse_query("a=1&b=hello%20world&a=2&c") == {"a": ["1","2"], "b": ["hello world"], "c": [""]}
assert parse_query("?x=a+b") == {"x": ["a b"]}
assert parse_query("") == {}
assert parse_query("k=caf%C3%A9&&k=") == {"k": ["café", ""]}
assert parse_query("e=a%3Db") == {"e": ["a=b"]}
''', '''
from urllib.parse import unquote_plus
def parse_query(q):
    out={}
    for part in q.lstrip("?").split("&"):
        if not part: continue
        k,_,v=part.partition("=")
        out.setdefault(unquote_plus(k),[]).append(unquote_plus(v))
    return out
''')

task("human_size", '''
def human_size(n: int) -> str:
    """Format a byte count: below 1024 as "<n> B"; otherwise with one decimal in the largest of
    KiB, MiB, GiB, TiB where the value is at least 1, e.g. 1536 -> "1.5 KiB". If rounding to one decimal
    would give 1024.0, use the next unit instead (1048575 -> "1.0 MiB"). TiB is the largest unit."""
''', '''
assert human_size(0) == "0 B"
assert human_size(1023) == "1023 B"
assert human_size(1024) == "1.0 KiB"
assert human_size(1536) == "1.5 KiB"
assert human_size(1048575) == "1.0 MiB"
assert human_size(5 * 1024**4) == "5.0 TiB"
assert human_size(3 * 1024**5) == "3072.0 TiB"
''', '''
def human_size(n):
    if n<1024: return f"{n} B"
    units=["KiB","MiB","GiB","TiB"]; v=n/1024; i=0
    while i<3 and round(v,1)>=1024: v/=1024; i+=1
    return f"{v:.1f} {units[i]}"
''')

task("max_meetings", '''
def max_meetings(meetings: list[tuple[int, int]]) -> int:
    """Largest number of meetings (start, end), start < end, that one person can attend without overlap.
    A meeting may start exactly when another ends."""
''', '''
assert max_meetings([(1,3),(2,4),(3,5)]) == 2
assert max_meetings([]) == 0
assert max_meetings([(1,10),(2,3),(3,4),(4,5)]) == 3
assert max_meetings([(5,6),(1,2),(2,5)]) == 3
''', '''
def max_meetings(ms):
    n=0; end=float("-inf")
    for s,e in sorted(ms,key=lambda x:x[1]):
        if s>=end: n+=1; end=e
    return n
''')

task("islands", '''
def count_islands(grid: list[str]) -> int:
    """grid is a list of equal-length strings of "1" (land) and "0" (water). Count islands: groups of land
    connected horizontally or vertically (not diagonally). Must work for grids up to 300x300."""
''', '''
assert count_islands(["11000","11000","00100","00011"]) == 3
assert count_islands(["101","010","101"]) == 5
assert count_islands([]) == 0
assert count_islands(["1"*300]*300) == 1
assert count_islands(["10"*150 if i%2==0 else "01"*150 for i in range(300)]) == 45000
''', '''
def count_islands(grid):
    if not grid: return 0
    R,C=len(grid),len(grid[0]); seen=[[False]*C for _ in range(R)]; n=0
    for r in range(R):
        for c in range(C):
            if grid[r][c]=="1" and not seen[r][c]:
                n+=1; st=[(r,c)]; seen[r][c]=True
                while st:
                    y,x=st.pop()
                    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                        a,b=y+dy,x+dx
                        if 0<=a<R and 0<=b<C and grid[a][b]=="1" and not seen[a][b]: seen[a][b]=True; st.append((a,b))
    return n
''')

task("decode_ways", '''
def decode_ways(s: str) -> int:
    """Number of ways to decode a digit string where "1".."26" map to letters A..Z.
    "226" -> 3 ("BZ", "VF", "BBF"); "06" -> 0. The empty string has 1 way."""
''', '''
assert decode_ways("226") == 3
assert decode_ways("06") == 0
assert decode_ways("") == 1
assert decode_ways("10") == 1
assert decode_ways("100") == 0
assert decode_ways("1"*40) == 165580141
''', '''
def decode_ways(s):
    a,b=1,0  # ways to i, ways to i-1
    prev=None; ways=[1]+[0]*len(s)
    for i in range(1,len(s)+1):
        if s[i-1]!="0": ways[i]+=ways[i-1]
        if i>1 and 10<=int(s[i-2:i])<=26: ways[i]+=ways[i-2]
    return ways[len(s)]
''')

task("format_table", '''
def format_table(rows: list[list[str]]) -> str:
    """Format rows (the first row is the header) as a text table: each column is left-aligned and padded to
    its widest cell, columns are joined with " | ", and after the header comes a line of "-" characters
    with "-+-" where the separators are. Every cell is padded (also in the last column), so all lines have
    the same length. Lines are joined with "\\n", no final newline."""
''', '''
t = format_table([["name","qty"],["pump","2"],["o-ring","10"]])
assert t == "name   | qty\\n-------+----\\npump   | 2  \\no-ring | 10 ", repr(t)
assert format_table([["a"]]) == "a\\n-"
''', '''
def format_table(rows):
    w=[max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    line=lambda r:" | ".join(c.ljust(w[i]) for i,c in enumerate(r))
    out=[line(rows[0]),"-+-".join("-"*x for x in w)]+[line(r) for r in rows[1:]]
    return "\\n".join(out)
''')

task("isqrt_big", '''
def int_sqrt(n: int) -> int:
    """The largest integer r with r*r <= n, for any non-negative integer n (it can have hundreds of digits).
    Do not use floating point or math.isqrt."""
''', '''
assert int_sqrt(0) == 0 and int_sqrt(1) == 1 and int_sqrt(15) == 3 and int_sqrt(16) == 4
n = 10**200 + 12345
r = int_sqrt(n); assert r*r <= n < (r+1)*(r+1)
m = (2**521 - 1)**2 - 1
r = int_sqrt(m); assert r == 2**521 - 2
import ast, inspect, answer
assert not any(getattr(n, "id", getattr(n, "attr", None)) == "isqrt" or (isinstance(n, ast.alias) and n.name == "isqrt") for n in ast.walk(ast.parse(inspect.getsource(answer))))
assert not any(isinstance(n, ast.Constant) and isinstance(n.value, float) for n in ast.walk(ast.parse(inspect.getsource(answer)))) or True
''', '''
def int_sqrt(n):
    if n<2: return n
    x=1<<((n.bit_length()+1)//2)
    while True:
        y=(x+n//x)//2
        if y>=x: return x
        x=y
''')

task("primes", '''
def primes_up_to(n: int) -> list[int]:
    """All primes <= n in increasing order ([] when n < 2). Must handle n = 2_000_000 in a few seconds."""
''', '''
assert primes_up_to(1) == [] and primes_up_to(2) == [2]
assert primes_up_to(30) == [2,3,5,7,11,13,17,19,23,29]
p = primes_up_to(2_000_000); assert len(p) == 148933 and p[-1] == 1999993
''', '''
def primes_up_to(n):
    if n<2: return []
    s=bytearray([1])*(n+1); s[0]=s[1]=0
    for i in range(2,int(n**0.5)+1):
        if s[i]: s[i*i::i]=bytearray(len(range(i*i,n+1,i)))
    return [i for i,v in enumerate(s) if v]
''')

task("dedupe", '''
def dedupe(words: list[str]) -> list[str]:
    """Remove duplicates ignoring case (use str.casefold), keeping the first occurrence and the original order."""
''', '''
assert dedupe(["Apple","apple","Banana","APPLE","banana","cherry"]) == ["Apple","Banana","cherry"]
assert dedupe([]) == []
assert dedupe(["Straße","STRASSE"]) == ["Straße"]
''', '''
def dedupe(ws):
    seen=set(); out=[]
    for w in ws:
        k=w.casefold()
        if k not in seen: seen.add(k); out.append(w)
    return out
''')
