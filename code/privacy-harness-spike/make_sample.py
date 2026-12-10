"""Generate a synthetic customer-transactions spreadsheet with known PII (ground truth).
All people/contacts here are fictional."""
import json, random
import pandas as pd

random.seed(7)
people = [
    ("Priya Raghavan", "priya.raghavan@gmail.com", "+91 98450 12345", "AKPPR4821K", "priya.r@okhdfcbank"),
    ("Rahul Menon", "rahul.menon82@yahoo.co.in", "98860 44172", "BQMPM7710L", "rahulmenon@ybl"),
    ("Meera Nair", "meera.nair@outlook.com", "+91-90080-55231", "CDLPN3390A", "meeranair@oksbi"),
    ("Arjun Shetty", "arjun.s@acmecorp.in", "080 4123 9987", "DFHPS1288Q", "arjun.shetty@okicici"),
    ("Fatima Sheikh", "fatima.sheikh91@gmail.com", "+91 99001 88420", "EKRPS5521M", "fatima91@paytm"),
    ("Venkatesh Iyer", "v.iyer@protonmail.com", "97409 33018", "FGLPI6634B", "venky.iyer@okaxis"),
    ("Sneha Kulkarni", "sneha.k@zohomail.in", "+91 70221 90876", "GHMPK2209C", "snehak@ibl"),
    ("Mohammed Irfan", "irfan.m@hotmail.com", "95380 21764", "HJNPI8843D", "irfanm@ybl"),
]
cities = ["Bengaluru", "Mumbai", "Chennai", "Pune", "Hyderabad", "Kochi"]
cats = ["Groceries", "Electronics", "Travel", "Dining", "Pharmacy", "Apparel"]
notes_pool = [
    ("", []),
    ("Regular order", []),
    ("Customer asked for GST invoice", []),
    ("Refund requested by Rahul's wife Meera Nair, call her on 9008055231", ["Rahul", "Meera Nair", "9008055231"]),
    ("Delivered to 14 Residency Road, Shanthala Nagar, Bengaluru 560025 (left with security)", ["14 Residency Road, Shanthala Nagar, Bengaluru 560025"]),
    ("Card ending 4417 declined twice; paid via UPI instead", ["4417"]),
    ("Complaint: item damaged. Escalated by Arjun Shetty to vendor", ["Arjun Shetty"]),
    ("Customer DOB 12/08/1991 verified for senior-citizen promo (not eligible)", ["12/08/1991"]),
    ("Aadhaar 4521 8890 1276 shared for KYC, please purge", ["4521 8890 1276"]),
    ("Gift for Kavya Reddy, send to kavya.reddy@gmail.com", ["Kavya Reddy", "kavya.reddy@gmail.com"]),
    ("Late delivery complaint, offered 10% coupon", []),
    ("Bulk order for office pantry", []),
]

rows, sensitive = [], set()
for i in range(30):
    name, email, phone, pan, upi = random.choice(people)
    note, note_pii = random.choice(notes_pool)
    rows.append({
        "txn_id": f"T-{1001+i}",
        "txn_date": f"2026-11-{random.randint(1, 28):02d}",
        "customer_name": name,
        "email": email,
        "phone": phone,
        "pan": pan,
        "upi_id": upi,
        "city": random.choice(cities),
        "category": random.choice(cats),
        "amount_inr": round(random.uniform(120, 48000), 2),
        "payment_method": random.choice(["UPI", "Card", "NetBanking", "COD"]),
        "notes": note,
    })
    sensitive.update([name, email, phone, pan, upi, *note_pii])

df = pd.DataFrame(rows)
df.to_excel("sample_transactions.xlsx", index=False)
json.dump(sorted(sensitive), open("ground_truth_sensitive.json", "w"), indent=1)
print(df.head(8).to_string())
print(f"\n{len(df)} rows, {len(sensitive)} distinct sensitive values in ground truth")
