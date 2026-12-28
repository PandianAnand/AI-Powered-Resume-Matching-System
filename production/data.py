"""Entirely fictional demonstration records. No names, contact details or real resumes."""
import random

ROLES = {
    "Backend engineering": ("Python", "REST APIs", "PostgreSQL", "Docker", "distributed systems", "Java"),
    "Data science": ("Python", "statistics", "machine learning", "SQL", "predictive modeling", "PyTorch"),
    "Finance": ("financial modeling", "forecasting", "Excel", "budgeting", "reconciliation", "SQL"),
    "Marketing": ("campaign strategy", "branding", "social media", "analytics", "copywriting", "SEO"),
    "People operations": ("recruiting", "employee relations", "onboarding", "HR operations", "payroll", "training"),
    "Mechanical engineering": ("CAD", "finite element analysis", "mechanical design", "prototyping", "MATLAB", "testing"),
    "Security engineering": ("network security", "incident response", "Python", "threat modeling", "Linux", "cryptography"),
    "Platform engineering": ("Kubernetes", "Docker", "Linux", "distributed systems", "CI/CD", "monitoring"),
}
# Queries are authored separately from the generated record templates.
QUERIES = [
    ("Build server-side web services backed by relational databases", "Backend engineering", ("REST APIs", "PostgreSQL")),
    ("Develop statistical predictions from structured datasets", "Data science", ("statistics", "predictive modeling")),
    ("Prepare projections and corporate spending plans", "Finance", ("forecasting", "budgeting")),
    ("Plan promotional initiatives and establish brand identity", "Marketing", ("campaign strategy", "branding")),
    ("Support new hires and resolve workplace concerns", "People operations", ("onboarding", "employee relations")),
    ("Design physical components and simulate structural behavior", "Mechanical engineering", ("mechanical design", "finite element analysis")),
    ("Investigate cyber incidents and assess adversarial risks", "Security engineering", ("incident response", "threat modeling")),
    ("Orchestrate containers and automate delivery pipelines", "Platform engineering", ("Kubernetes", "CI/CD")),
    ("Python developer building REST APIs and Docker services", "Backend engineering", ("Python", "REST APIs", "Docker")),
    ("Machine learning specialist using PyTorch and SQL", "Data science", ("machine learning", "PyTorch", "SQL")),
    ("Financial analyst using Excel and reconciliation", "Finance", ("Excel", "reconciliation")),
    ("Operate Linux infrastructure with monitoring and Kubernetes", "Platform engineering", ("Linux", "monitoring", "Kubernetes")),
]

def generate(count=2714, seed=42):
    rng = random.Random(seed)
    roles = list(ROLES)
    records = []
    for i in range(count):
        role = roles[i % len(roles)]
        skills = rng.sample(ROLES[role], rng.randint(2, 5))
        if rng.random() < .4:
            other = rng.choice([x for x in roles if x != role])
            skills += [rng.choice(ROLES[other])]
        skills = sorted(set(skills))
        project = rng.choice(("internal prototype", "team project", "maintenance initiative", "technical demonstration"))
        text = f"Fictional {role} profile. Contributed to a {project}. Practiced " + ", ".join(skills) + "."
        records.append({"id": i, "title": role, "skills": skills, "text": text})
    return records

def relevance(record, role, required):
    """Synthetic proxy, not human relevance judgment or employment suitability."""
    if record["title"] != role:
        return 0
    overlap = len(set(required) & set(record["skills"]))
    return 2 if overlap == len(required) else int(overlap > 0)
