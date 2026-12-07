"""One-shot data collection:  python collect.py

Needs (same folder):  PRIVATE_id_map.csv (volunteer_id,github_username)  and  survey/volunteers.csv (volunteer_id,emails)
Clones each volunteer's public non-fork repos, keeps ONLY that volunteer's commits (matched by commit
e-mail or GitHub noreply address), anonymises and scrubs them.
Writes:  data/commits_all.csv (everyone matched)  data/commits.csv (>= MIN_ACTIVE_DAYS)  data/quality.csv
"""
import json, os, subprocess, sys, urllib.error, urllib.request
from collections import Counter
import pandas as pd
from codelens.extract import extract_repo, _load_volunteers
from codelens.features import annotate_commits, scrub, compute_daily

MAX_REPOS = 6
MIN_ACTIVE_DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
NOREPLY = "@users.noreply.github.com"


def clean_username(u):
    u = str(u).strip().rstrip("/")
    if "github.com/" in u.lower():
        u = u.split("github.com/")[-1].split("/")[0]
    return u.lstrip("@").strip()


class RateLimited(Exception):
    pass


def list_repos(user):
    if not user or " " in user:
        print(f"  ! '{user}' is not a valid GitHub username (no spaces allowed) - fix it in PRIVATE_id_map.csv")
        return []
    headers = {"User-Agent": "codelens"}
    if os.environ.get("GITHUB_TOKEN"):                       # optional: raises the limit from 60 to 5000 per hour
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"].strip()
    url = f"https://api.github.com/users/{user}/repos?per_page=100&sort=pushed"
    try:
        data = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30))
    except urllib.error.HTTPError as e:
        if e.code == 403:
            raise RateLimited()
        print(f"  ! cannot list repos for {user}: HTTP {e.code} (username may not exist)")
        return []
    except Exception as e:
        print(f"  ! cannot list repos for {user}: {e}")
        return []
    return [r["clone_url"] for r in data if not r.get("fork")][:MAX_REPOS]


def cached_dirs(user):
    if not os.path.isdir("repos"):
        return []
    return [os.path.join("repos", n) for n in sorted(os.listdir("repos")) if n.lower().startswith(user.lower() + "__")]


def clone_all(id_map):
    os.makedirs("repos", exist_ok=True)
    dirs, limited = [], False
    for _, r in id_map.iterrows():
        user = clean_username(r["github_username"])
        have = cached_dirs(user)
        if have:                                              # already cloned: no GitHub lookup needed
            print(f"{r['volunteer_id']}: {user}  (using {len(have)} cloned repos)")
            dirs += have
            continue
        print(f"{r['volunteer_id']}: {user}")
        if limited:
            continue
        try:
            urls = list_repos(user)
        except RateLimited:
            limited = True
            print("  ! GitHub rate limit reached. Wait ~1 hour, or use a free token (see instructions). "
                  "Continuing with repos that are already cloned.")
            continue
        for url in urls:
            d = os.path.join("repos", f"{user}__{url.rstrip('/').split('/')[-1].replace('.git','')}")
            if not os.path.isdir(d):
                res = subprocess.run(["git", "clone", "-q", url, d], capture_output=True, text=True)
                if res.returncode != 0:
                    print(f"  ! clone failed: {url}"); continue
            dirs.append(d)
    return dirs


def emails_in(d):
    out = subprocess.run(["git", "-C", d, "log", "--format=%ae"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout.split()
    return [e.lower() for e in out]


def mask(e):
    name, _, dom = e.partition("@")
    return name[:2] + "***@" + dom


def collect_from_dirs(dirs, mapping, user2id):
    frames = []
    for d in dirs:
        m = dict(mapping)
        for e in set(emails_in(d)):
            if e.endswith(NOREPLY):
                u = e.split("@")[0].split("+")[-1]
                if u in user2id:
                    m[e] = user2id[u]
        try:
            df = extract_repo(d, m)
        except subprocess.CalledProcessError as ex:
            print(f"  ! skipped {d}: {(ex.stderr or '').strip()[:120] or 'git error'}")
            continue
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def user_dirs(dirs, user):
    return [d for d in dirs if os.path.basename(d).lower().startswith(user.lower() + "__")]


def infer_email(user, dirs, mapping):
    """Most common commit e-mail in the volunteer's OWN repos (not already claimed by someone else)."""
    cnt = Counter(e for d in user_dirs(dirs, user) for e in emails_in(d) if e not in mapping)
    return cnt.most_common(1)[0][0] if cnt else None


def run_extraction(id_map, dirs, mapping, user2id):
    raw = collect_from_dirs(dirs, mapping, user2id)
    have = set(raw["author"]) if not raw.empty else set()
    extra = []
    for v, u in zip(id_map.volunteer_id, id_map.github_username):
        if v in have:
            continue
        user = clean_username(u)
        e = infer_email(user, dirs, mapping)
        if e:
            mapping[e] = v
            print(f"  {v} ({user}): no commits matched the form e-mail -> inferred commit e-mail {mask(e)} from their own repos (please sanity-check)")
            extra.append(collect_from_dirs(user_dirs(dirs, user), mapping, user2id))
    frames = [f for f in [raw] + extra if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    id_map = pd.read_csv("PRIVATE_id_map.csv")
    mapping = _load_volunteers("survey/volunteers.csv")
    user2id = {clean_username(u).lower(): v for v, u in zip(id_map.volunteer_id, id_map.github_username)}
    dirs = clone_all(id_map)
    raw = run_extraction(id_map, dirs, mapping, user2id)
    if raw.empty:
        sys.exit("No commits matched. Check the e-mails in survey/volunteers.csv (see hints above).")
    raw = raw.drop_duplicates(subset=["author", "ts", "message"])
    # prefix file names with the repo so identical names (README.md) in different repos are not "reworked"
    raw["files"] = [ "|".join(f"{r}/{f}" for f in str(fs).split("|") if f) for r, fs in zip(raw["repo"], raw["files"]) ]
    ann = annotate_commits(raw)
    daily = compute_daily(ann)
    q = daily.groupby("author").agg(active_days=("date", "count"), commits=("n_commits", "sum"),
                                    first=("date", "min"), last=("date", "max")).reset_index()
    os.makedirs("data", exist_ok=True)
    q.to_csv("data/quality.csv", index=False)
    scrub(ann).to_csv("data/commits_all.csv", index=False)
    keep = q[q.active_days >= MIN_ACTIVE_DAYS].author
    scrub(ann[ann.author.isin(keep)]).to_csv("data/commits.csv", index=False)
    print("\n", q.to_string(index=False))
    print(f"\nMatched {len(q)} volunteers -> data/commits_all.csv  ({len(keep)} have >= {MIN_ACTIVE_DAYS} active days)")

    missing = sorted(set(id_map.volunteer_id) - set(q.author))
    if missing:
        print("\nNO MATCHING COMMITS for:", missing)
        print("Hints: e-mails actually found in their cloned repos (masked). If one is theirs, add it to")
        print("survey/volunteers.csv in that person's row, separated by ';' (no spaces), then run this again.")
        for v in missing:
            user = clean_username(id_map.loc[id_map.volunteer_id == v, "github_username"].iloc[0])
            ud = user_dirs(dirs, user)
            if not ud:
                print(f"  {v} ({user}): no public repos cloned (private / empty / wrong username)"); continue
            cnt = Counter(e for d in ud for e in emails_in(d))
            print(f"  {v} ({user}):", ", ".join(f"{mask(e)} x{c}" for e, c in cnt.most_common(3)) or "repos have no commits")


if __name__ == "__main__":
    main()
