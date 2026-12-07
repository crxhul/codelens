import os, sys
import pandas as pd

SCALE = {"always": 100, "often": 75, "sometimes": 50, "seldom": 25,
         "never": 0, "never/almost never": 0, "never or almost never": 0, "almost never": 0}

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "responses.csv")
user_col = next(c for c in df.columns if "username" in c.lower())
mail_col = next((c for c in df.columns if "email" in c.lower()), None)      # e-mail question is optional now
items = [c for c in df.columns
         if df[c].notna().any() and df[c].dropna().astype(str).str.strip().str.lower().isin(SCALE).all()]
print(f"Found {len(items)} questionnaire items:")
for c in items: print("  -", c)

num = df[items].apply(lambda col: col.astype(str).str.strip().str.lower().map(SCALE))
score = num.mean(axis=1)
k = num.shape[1]
if k > 1 and len(num) > 2:
    alpha = k / (k - 1) * (1 - num.var(ddof=1).sum() / num.sum(axis=1).var(ddof=1))
    print(f"Cronbach's alpha over {k} items, n={len(num)}: {alpha:.2f}  (>= 0.70 is acceptable; report this in the paper)")

ids = [f"V{i+1:02d}" for i in range(len(df))]
emails = (df[mail_col].fillna("").astype(str).str.replace(r"[,;\s]+", ";", regex=True) if mail_col else pd.Series([""] * len(df)))
users = df[user_col].astype(str).str.strip()
vol = pd.DataFrame({"volunteer_id": ids, "emails": emails})
idm = pd.DataFrame({"volunteer_id": ids, "github_username": users})

# keep manual fixes made earlier (corrected usernames / added e-mails) for volunteers that already exist
os.makedirs("survey", exist_ok=True)
if os.path.exists("PRIVATE_id_map.csv"):
    old = pd.read_csv("PRIVATE_id_map.csv").set_index("volunteer_id")["github_username"].to_dict()
    idm["github_username"] = [old.get(v, u) for v, u in zip(idm.volunteer_id, idm.github_username)]
if os.path.exists("survey/volunteers.csv"):
    old = pd.read_csv("survey/volunteers.csv").set_index("volunteer_id")["emails"].dropna().to_dict()
    vol["emails"] = [old.get(v, e) for v, e in zip(vol.volunteer_id, vol.emails)]
vol.to_csv("survey/volunteers.csv", index=False)
idm.to_csv("PRIVATE_id_map.csv", index=False)
pd.DataFrame({"author": ids, "survey": score.round(2)}).to_csv("survey/survey_scores.csv", index=False)
print(f"Wrote {len(ids)} volunteers (earlier manual fixes kept): survey/volunteers.csv, survey/survey_scores.csv, PRIVATE_id_map.csv")
