"""
Step 1 - Synthetic dataset generation.

Reads the fictional knowledge base (data/knowledge_base.json) and writes:
  data/corpus_train.txt, data/corpus_val.txt, data/corpus_test.txt   (pretraining text)
  data/sft_train.jsonl                                               (QA pairs for fine-tuning)
  data/qa_eval.jsonl                                                 (held-out QA evaluation set)
  data/cloze_probe.jsonl                                             (fact-completion probes)

Methodology: the knowledge base is small and fixed (8 scholarships x 10 attributes + ~18 office
facts). Paraphrase templates (written with a generative AI assistant and then hand-checked) express
each fact in many different ways, and document "wrappers" place those sentences into different
genres: formal policy, FAQ, staff email, advisor reply, student notice, newsletter, committee
minutes, checklist, social post, annual summary and comparison memo. The same fact therefore
appears many times with different wording and context, which is what the project brief asks for.
Every value comes from the knowledge base, so the corpus can never contradict itself.

Run:  python src/generate_data.py --seed 1728
"""
import argparse, json, os, random, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EOT = "<|endoftext|>"


def lowfirst(s):
    """Lower-case the first letter unless the sentence starts with a proper name/number."""
    keep = ("The ", "Texas", "Students", "Only", "Each", "Applications", "Recipients", "Renewal", "Eligibility", "Applicants", "Along", "To ", "A ", "If ", "You", "Submit", "Late", "Up ")
    if s[0].isupper() and any(s.startswith(k) for k in keep):
        return s[0].lower() + s[1:]
    return s


def cap(s):
    return s[0].upper() + s[1:]


# ----------------------------------------------------------------------------------------------
# Fact paraphrase templates.  {name}=full name, {short}=short name, other fields from the KB.
# ----------------------------------------------------------------------------------------------
T = {
    "amount": [
        "The {name} provides {amount} per academic year.",
        "Recipients of the {name} receive {amount} each year.",
        "Each {short} is worth {amount} a year.",
        "If you are selected for the {name}, you will receive {amount} per year.",
        "The annual value of the {name} is {amount}.",
        "The {name} pays {amount} toward tuition and fees every academic year.",
        "Students who earn the {name} get {amount} annually.",
        "The award amount for the {name} is {amount} per year.",
    ],
    "gpa": [
        "Applicants for the {name} need a minimum GPA of {gpa}.",
        "To qualify for the {name}, students must have at least a {gpa} GPA.",
        "The {name} requires a cumulative GPA of {gpa} or higher.",
        "A GPA of {gpa} is the minimum for the {short}.",
        "Students with a GPA below {gpa} are not eligible for the {name}.",
        "The minimum grade point average for the {name} is {gpa}.",
        "You must hold a GPA of {gpa} or above to be considered for the {short}.",
    ],
    "audience": [
        "The {name} is open to {audience}.",
        "Only {audience} may apply for the {name}.",
        "The {name} is designed for {audience}.",
        "The {name} was created to support {audience}.",
        "Eligibility for the {name} is limited to {audience}.",
        "The {short} is reserved for {audience}.",
    ],
    "deadline": [
        "Applications for the {name} are due {deadline}.",
        "The deadline to apply for the {name} is {deadline}.",
        "Submit your {short} application by {deadline}.",
        "{deadline} is the last day to apply for the {name}.",
        "The {name} application closes on {deadline}.",
        "Students must apply for the {name} no later than {deadline}.",
        "Late applications for the {name} are not accepted after {deadline}.",
    ],
    "requirement": [
        "Applicants for the {name} must submit {requirement}.",
        "The {name} application requires {requirement}.",
        "Along with the {application}, {short} candidates must provide {requirement}.",
        "To complete the {name} application, upload {requirement}.",
        "A complete {short} file includes {requirement}.",
        "The required document for the {name} is {requirement}.",
    ],
    "awards": [
        "{awards} students receive the {name} each year.",
        "The {name} is given to {awards} students annually.",
        "Up to {awards} awards of the {name} are made each year.",
        "Each year the {committee} selects {awards} recipients for the {name}.",
        "The office funds {awards} {short} awards per year.",
    ],
    "renew_yes": [
        "The {name} is renewable for up to {years} years if the student continues to {renewal}.",
        "To keep the {name}, recipients must {renewal}.",
        "Renewal of the {name} requires that students {renewal}.",
        "The {short} can be renewed for a total of {years} years; recipients must {renewal}.",
        "Students may hold the {name} for {years} years as long as they {renewal}.",
    ],
    "renew_no": [
        "The {name} is a one-year award and is not renewable, but students may apply again the next year.",
        "The {name} is not renewable; it covers one academic year only.",
        "Recipients of the {short} hold it for one year and must reapply to be considered again.",
        "The {name} cannot be renewed automatically, so students reapply each year.",
    ],
}

OFFICE_T = {
    "location": [
        "The {office} is located in {location}.",
        "You can visit the {office} in {location}.",
        "Our office is in {location} on the Lubbock campus.",
        "Students can find the scholarship staff in {location}.",
    ],
    "hours": [
        "The {office} is open {hours}.",
        "Office hours are {hours}.",
        "Walk-in advising is available {hours}.",
        "Staff are available to help {hours}.",
    ],
    "phone": [
        "You can call the {office} at {phone}.",
        "The phone number for the scholarship office is {phone}.",
        "For questions, call {phone}.",
        "Reach a scholarship advisor by phone at {phone}.",
    ],
    "email": [
        "Questions can be emailed to {email}.",
        "The scholarship office email address is {email}.",
        "Send your questions to {email}.",
        "Email {email} for help with your application.",
    ],
    "portal": [
        "All scholarship applications are submitted through the {portal}.",
        "Students apply online using the {portal}.",
        "The {portal} is where students submit scholarship applications.",
        "Log in to the {portal} to start your application.",
    ],
    "application": [
        "Students complete one {application} to be considered for most scholarships.",
        "The {application} lets students apply for many scholarships at once.",
        "One form, the {application}, is used for most university scholarships.",
    ],
    "opens": [
        "The {application} opens on {application_opens} each year.",
        "Students can begin applying on {application_opens}.",
        "The {portal} opens for new applications on {application_opens}.",
        "Scholarship season begins on {application_opens}, when the {application} opens.",
    ],
    "notify": [
        "Award decisions are announced on {award_notification}.",
        "Students are notified of scholarship decisions on {award_notification}.",
        "The {office} sends award notifications on {award_notification}.",
        "Expect to hear about your scholarship by {award_notification}.",
    ],
    "accept": [
        "Students must accept a scholarship offer within {acceptance_window} in the {portal}.",
        "An award offer must be accepted within {acceptance_window} or it may be cancelled.",
        "Recipients have {acceptance_window} to accept their award.",
        "If an offer is not accepted within {acceptance_window}, the funds go to another student.",
    ],
    "disburse": [
        "Scholarship funds are paid {disbursement}.",
        "Each award is split, with {disbursement}.",
        "The office disburses awards {disbursement}.",
    ],
    "enroll": [
        "Undergraduate recipients must be enrolled in at least {enrollment_undergrad} each semester.",
        "To receive funds, undergraduates must carry {enrollment_undergrad} and graduate students must carry {enrollment_grad}.",
        "Graduate students must be enrolled in at least {enrollment_grad} to receive a scholarship.",
        "Full-time enrollment means {enrollment_undergrad} for undergraduates and {enrollment_grad} for graduate students.",
    ],
    "max": [
        "A student may hold no more than {max_awards} institutional scholarships at the same time.",
        "The office limits each student to {max_awards} university scholarships per year.",
        "Students can receive at most {max_awards} institutional scholarships at once.",
    ],
    "appeal": [
        "Students who lose a renewable scholarship may file an appeal within {appeal_window}.",
        "Appeals must be submitted to the {committee} within {appeal_window}.",
        "A student has {appeal_window} to appeal a scholarship decision.",
    ],
    "committee": [
        "Applications are reviewed by the {committee}.",
        "The {committee} reviews every complete application.",
        "Final selections are made by the {committee}.",
    ],
}

FACT_KEYS = ["amount", "gpa", "audience", "deadline", "requirement", "awards", "renew"]


def fact_sentence(s, key, ctx, rng):
    if key == "renew":
        key = "renew_yes" if s["renewable"] else "renew_no"
    return rng.choice(T[key]).format(**{**ctx, **s})


def office_sentence(key, ctx, rng):
    return rng.choice(OFFICE_T[key]).format(**ctx)


def office_ctx(kb):
    o = dict(kb["office"])
    o["office"] = o["name"]
    return o


# ----------------------------------------------------------------------------------------------
# Document wrappers: each returns one document as a string.
# ----------------------------------------------------------------------------------------------
STAFF_NAMES = ["Scholarship Office Staff", "Scholarship Coordinator", "Financial Aid Advisor",
               "Assistant Director of Scholarships", "Scholarship Outreach Team"]
STUDENT_NAMES = ["Maria", "James", "Aisha", "Daniel", "Priya", "Carlos", "Emily", "Kevin",
                 "Sofia", "Tyler", "Grace", "Luis", "Hannah", "Marcus", "Olivia", "Noah"]


def doc_policy(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    num = rng.randint(100, 999)
    head = rng.choice([
        f"TEXAS TECH UNIVERSITY\n{ctx['office']}\nPolicy {num}: {s['name']}",
        f"Scholarship Policy {num} - {s['name']}\nIssued by the {ctx['office']}",
        f"Official Policy Statement: {s['name']}",
    ])
    sections = [("Purpose", "audience"), ("Award Amount", "amount"), ("Academic Requirement", "gpa"),
                ("Application Deadline", "deadline"), ("Required Documents", "requirement"),
                ("Number of Awards", "awards"), ("Renewal", "renew")]
    if rng.random() < 0.5:
        lines = [head, ""]
        for i, (title, k) in enumerate(sections, 1):
            lines.append(f"Section {i}. {title}. {fact_sentence(s, k, ctx, rng)}")
        lines.append(f"Section {len(sections) + 1}. Administration. {office_sentence('committee', ctx, rng)}")
    else:
        keys = [k for _, k in sections]
        body = " ".join(fact_sentence(s, k, ctx, rng) for k in keys)
        lines = [head, "", body, office_sentence(rng.choice(["enroll", "disburse", "committee"]), ctx, rng)]
    return "\n".join(lines)


FAQ_Q = {
    "amount": ["How much is the {name} worth?", "What is the award amount of the {short}?",
               "How much money does the {name} provide?"],
    "gpa": ["What GPA do I need for the {name}?", "Is there a minimum GPA for the {short}?"],
    "audience": ["Who can apply for the {name}?", "Who is eligible for the {short}?"],
    "deadline": ["When is the {name} deadline?", "When are {short} applications due?"],
    "requirement": ["What do I need to submit for the {name}?", "What documents does the {short} require?"],
    "awards": ["How many {short} awards are given each year?", "How many students receive the {name}?"],
    "renew": ["Can the {name} be renewed?", "Is the {short} renewable?"],
}
FAQ_OFFICE_Q = {
    "location": ["Where is the scholarship office?"], "hours": ["When is the scholarship office open?"],
    "phone": ["What is the scholarship office phone number?"], "email": ["How can I email the scholarship office?"],
    "portal": ["Where do I submit my scholarship application?"], "opens": ["When does the application open?"],
    "notify": ["When will I find out if I received a scholarship?"],
    "accept": ["How long do I have to accept my award?"], "disburse": ["How are scholarship funds paid out?"],
    "enroll": ["How many credit hours do I need to keep my scholarship?"],
    "max": ["How many scholarships can I hold at once?"], "appeal": ["Can I appeal a scholarship decision?"],
}


def doc_faq(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    lines = [rng.choice([f"Frequently Asked Questions: {s['name']}", f"{s['short']} FAQ",
                         f"FAQ - {s['name']} - {ctx['office']}"]), ""]
    keys = rng.sample(FACT_KEYS, rng.randint(4, 7))
    for k in keys:
        lines.append("Q: " + rng.choice(FAQ_Q[k]).format(**s))
        lines.append("A: " + fact_sentence(s, k, ctx, rng))
        lines.append("")
    for k in rng.sample(list(FAQ_OFFICE_Q), rng.randint(1, 3)):
        lines.append("Q: " + rng.choice(FAQ_OFFICE_Q[k]))
        lines.append("A: " + office_sentence(k, ctx, rng))
        lines.append("")
    return "\n".join(lines).strip()


def doc_staff_email(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    to = rng.choice(["Academic Advisors", "All Scholarship Staff", "College Advising Centers",
                     "Student Success Coaches", "Department Chairs"])
    subj = rng.choice([f"Reminder: {s['short']} deadline", f"Update on the {s['name']}",
                       f"Please share: {s['name']} details", f"{s['short']} talking points"])
    keys = rng.sample(FACT_KEYS, rng.randint(3, 5))
    body = " ".join(fact_sentence(s, k, ctx, rng) for k in keys)
    opener = rng.choice(["Hi team,", "Hello everyone,", "Good morning,", "Dear colleagues,"])
    intro = rng.choice([
        "As you meet with students this month, please keep the following details in mind.",
        "A quick reminder about one of our most popular awards.",
        "Several students have asked about this award, so here is a summary.",
        "Please pass this information along to any students who may qualify.",
    ])
    close = rng.choice(["Thanks,", "Best regards,", "Thank you for your help,"])
    extra = office_sentence(rng.choice(["portal", "notify", "accept", "email"]), ctx, rng)
    return (f"From: {rng.choice(STAFF_NAMES)}\nTo: {to}\nSubject: {subj}\n\n{opener}\n\n{intro} {body}"
            f"\n\n{extra}\n\n{close}\n{ctx['office']}")


def doc_advisor_reply(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    who = rng.choice(STUDENT_NAMES)
    ask = rng.choice([
        f"I wanted to know if I could apply for the {s['name']}.",
        f"Could you tell me more about the {s['short']}?",
        f"Am I eligible for the {s['name']}?",
        f"What do I need to do to get the {s['short']}?",
    ])
    keys = rng.sample(FACT_KEYS, rng.randint(3, 5))
    ans = " ".join(fact_sentence(s, k, ctx, rng) for k in keys)
    return (f"Student message from {who}: Hello, {ask} Thank you.\n\n"
            f"Advisor reply: Hi {who}, thanks for reaching out. {ans} "
            f"{office_sentence(rng.choice(['hours', 'phone', 'location', 'email']), ctx, rng)} "
            f"{rng.choice(['Good luck with your application!', 'Let me know if you have more questions.', 'Wreck em!'])}")


def doc_notice(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    head = rng.choice(["ATTENTION RED RAIDERS!", "STUDENT NOTICE", "SCHOLARSHIP ALERT",
                       "Important Notice for Students", "Now Accepting Applications"])
    keys = ["deadline"] + rng.sample([k for k in FACT_KEYS if k != "deadline"], rng.randint(2, 4))
    rng.shuffle(keys)
    body = " ".join(fact_sentence(s, k, ctx, rng) for k in keys)
    tail = office_sentence(rng.choice(["portal", "opens", "phone", "email"]), ctx, rng)
    return f"{head}\n{s['name']}\n\n{body} {tail}"


def doc_newsletter(kb, ctx, rng):
    picks = rng.sample(kb["scholarships"], rng.randint(2, 3))
    lines = [rng.choice(["Raider Scholarship Newsletter", "The Scholarship Corner",
                         "Monthly Scholarship Update", "Financial Aid News"]), ""]
    lines.append(rng.choice([
        "Scholarship season is here, and there are several awards worth knowing about.",
        "This month we are highlighting a few scholarships with upcoming deadlines.",
        "Here are some opportunities for students across campus.",
    ]))
    for s in picks:
        keys = rng.sample(FACT_KEYS, rng.randint(2, 4))
        lines.append(f"{s['name']}. " + " ".join(fact_sentence(s, k, ctx, rng) for k in keys))
    lines.append(office_sentence(rng.choice(["opens", "notify", "max", "application"]), ctx, rng))
    return "\n\n".join(lines)


def doc_minutes(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    month = rng.choice(["September", "October", "November", "January", "February", "March"])
    lines = [f"Minutes of the {ctx['committee']}, {month} meeting", ""]
    lines.append(f"The committee reviewed the {s['name']}.")
    keys = rng.sample(FACT_KEYS, rng.randint(3, 5))
    for k in keys:
        lines.append("The committee confirmed the following: " + fact_sentence(s, k, ctx, rng))
    lines.append("Other business: " + office_sentence(rng.choice(["appeal", "accept", "max", "enroll"]), ctx, rng))
    lines.append("The meeting was adjourned.")
    return "\n".join(lines)


def doc_checklist(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    lines = [rng.choice([f"Application Checklist: {s['name']}", f"{s['short']} - Before You Apply",
                         f"Checklist for the {s['short']}"]), ""]
    lines.append(f"- Confirm that you are one of the {s['audience']}.")
    lines.append(f"- Check that your GPA is at least {s['gpa']}.")
    lines.append(f"- Prepare {s['requirement']}.")
    lines.append(f"- Complete the {ctx['application']} in the {ctx['portal']}.")
    lines.append(f"- Submit everything by {s['deadline']}.")
    if rng.random() < 0.6:
        lines.append(f"- Remember: the award is {s['amount']} per year.")
    return "\n".join(lines)


def doc_social(kb, ctx, rng):
    s = rng.choice(kb["scholarships"])
    k1, k2 = rng.sample(FACT_KEYS, 2)
    tag = rng.choice(["#WreckEm", "#RaiderScholarships", "#TTUScholarships", "#RedRaiderPride"])
    return (f"{rng.choice(['Reminder!', 'Heads up, Red Raiders!', 'Did you know?', 'Do not miss this!'])} "
            f"{fact_sentence(s, k1, ctx, rng)} {fact_sentence(s, k2, ctx, rng)} "
            f"Apply in the {ctx['portal']}. {tag}")


def doc_annual(kb, ctx, rng):
    year = rng.randint(2019, 2026)
    lines = [f"{ctx['office']} Annual Summary, {year}-{year + 1} Academic Year", ""]
    lines.append(rng.choice(["The following institutional scholarships were offered this year.",
                             "This report summarizes the scholarships managed by the office.",
                             "Below is an overview of our scholarship programs."]))
    for s in rng.sample(kb["scholarships"], rng.randint(4, 8)):
        k = rng.choice(["amount", "awards", "deadline", "gpa"])
        lines.append(f"* {s['name']}: {s['amount']} per year, {s['awards']} awards, minimum GPA {s['gpa']}."
                     if rng.random() < 0.5 else "* " + fact_sentence(s, k, ctx, rng))
    lines.append(office_sentence(rng.choice(["committee", "disburse", "max"]), ctx, rng))
    return "\n".join(lines)


def doc_compare(kb, ctx, rng):
    a, b = rng.sample(kb["scholarships"], 2)
    k = rng.choice(["amount", "gpa", "deadline", "audience", "requirement"])
    joiner = rng.choice(["In comparison,", "By contrast,", "Meanwhile,", "On the other hand,"])
    return (f"{rng.choice(['Comparing two awards', 'Which scholarship fits you?', 'Scholarship comparison'])}\n\n"
            f"{fact_sentence(a, k, ctx, rng)} {joiner} {lowfirst(fact_sentence(b, k, ctx, rng))} "
            f"{fact_sentence(a, rng.choice(FACT_KEYS), ctx, rng)} {fact_sentence(b, rng.choice(FACT_KEYS), ctx, rng)}")


def doc_office_info(kb, ctx, rng):
    keys = rng.sample(list(OFFICE_T), rng.randint(5, 9))
    head = rng.choice([f"About the {ctx['office']}", "How to Apply for Scholarships at Texas Tech",
                       "Scholarship Office General Information", "Scholarship Rules Every Student Should Know"])
    return head + "\n\n" + " ".join(office_sentence(k, ctx, rng) for k in keys)


DOC_TYPES = [(doc_policy, 2), (doc_faq, 2), (doc_staff_email, 2), (doc_advisor_reply, 2),
             (doc_notice, 2), (doc_newsletter, 1), (doc_minutes, 1), (doc_checklist, 1),
             (doc_social, 1), (doc_annual, 1), (doc_compare, 1), (doc_office_info, 1.5)]


# ----------------------------------------------------------------------------------------------
# Question answering data.  SFT and EVAL use DIFFERENT question templates so evaluation includes
# previously unseen question formulations.
# ----------------------------------------------------------------------------------------------
SFT_Q = {
    "amount": ["How much is the {name} worth?", "What is the award amount for the {name}?",
               "How much money does the {name} give each year?", "What is the yearly value of the {short}?"],
    "gpa": ["What GPA is required for the {name}?", "What is the minimum GPA for the {short}?",
            "What grade point average do I need for the {name}?"],
    "audience": ["Who is eligible for the {name}?", "Who can apply for the {short}?",
                 "Which students is the {name} for?"],
    "deadline": ["When is the deadline for the {name}?", "When are applications for the {short} due?",
                 "What is the last day to apply for the {name}?"],
    "requirement": ["What document is required for the {name}?", "What must I submit for the {short}?",
                    "What extra material does the {name} application need?"],
    "awards": ["How many students receive the {name} each year?", "How many {short} awards are given?"],
    "renew": ["Is the {name} renewable?", "Can I renew the {short}?"],
}
EVAL_Q = {
    "amount": ["If I win the {name}, how much will I get per year?"],
    "gpa": ["My GPA is low. What is the cutoff for the {name}?"],
    "audience": ["I want to know whether I qualify. Who is the {name} meant for?"],
    "deadline": ["By what date should my {name} application be in?"],
    "requirement": ["Besides the general application, what does the {name} ask me to upload?"],
    "awards": ["How many {name} recipients are chosen annually?"],
    "renew": ["Does the {name} last more than one year?"],
}
SFT_OFFICE_Q = {
    "location": ["Where is the scholarship office located?", "Where can I find the Office of Scholarships and Financial Aid?"],
    "hours": ["What are the scholarship office hours?", "When is the scholarship office open?"],
    "phone": ["What is the phone number of the scholarship office?", "How do I call the scholarship office?"],
    "email": ["What is the scholarship office email address?", "How can I email the scholarship office?"],
    "portal": ["Where do I submit scholarship applications?", "What website do I use to apply for scholarships?"],
    "opens": ["When does the General Scholarship Application open?", "When can I start applying for scholarships?"],
    "notify": ["When are scholarship decisions announced?", "When will I hear about my scholarship?"],
    "accept": ["How long do I have to accept a scholarship offer?", "What is the deadline to accept an award?"],
    "max": ["How many institutional scholarships can one student hold?", "Is there a limit on how many scholarships I can have?"],
    "appeal": ["How long do I have to file a scholarship appeal?", "What is the appeal window?"],
    "enroll": ["How many credit hours must an undergraduate recipient take?", "What enrollment is required for undergraduates?"],
}
EVAL_OFFICE_Q = {
    "location": ["In which building and room is the scholarship office?"],
    "phone": ["What number should I dial to reach a scholarship advisor?"],
    "portal": ["Which online system do students use to apply?"],
    "notify": ["On what date do students learn about award decisions?"],
    "accept": ["After I get an offer, how many days do I have to say yes?"],
    "max": ["What is the maximum number of university scholarships a student can receive at once?"],
}

# --- Added in SFT round 2 (more question diversity). Written AFTER seeing round-1 errors on EVAL_Q,
# so EVAL_Q results for round 2 are optimistic; EVAL_Q2 below was written BEFORE round-2 training
# and never inspected while tuning, and is the clean measure of generalisation.
SFT_Q_EXTRA = {
    "amount": ["How much is the {short}?", "What does the {name} pay?", "Tell me the amount of the {name}.",
               "How big is the {short} award?"],
    "gpa": ["What GPA cutoff applies to the {name}?", "How high does my GPA need to be for the {short}?",
            "Is there a GPA requirement for the {name}?", "What is the GPA requirement for the {short}?"],
    "audience": ["Who qualifies for the {name}?", "Am I eligible for the {short}? Who is it for?",
                 "Which students can receive the {name}?", "What students are eligible for the {short}?"],
    "deadline": ["What date is the {name} due?", "By when do I need to apply for the {short}?",
                 "When do {name} applications close?", "What is the due date for the {short}?"],
    "requirement": ["What do I need to upload for the {name}?", "Which documents are needed for the {short}?",
                    "What else do I submit with my {name} application?", "What does the {short} application require?"],
    "awards": ["How many {name} recipients are selected each year?", "How many people get the {short} per year?",
               "How many awards does the {name} make annually?", "How many students are chosen for the {short}?"],
    "renew": ["Can I keep the {name} for more than a year?", "Does the {short} renew each year?",
              "How long can I hold the {name}?", "Will the {short} be renewed?"],
}
SFT_OFFICE_Q_EXTRA = {
    "location": ["What building is the scholarship office in?", "Where do I go to meet a scholarship advisor?"],
    "hours": ["What time does the scholarship office open?", "Is the scholarship office open on weekdays?"],
    "phone": ["What number do I call for scholarship questions?", "Can I phone the scholarship office?"],
    "email": ["Where do I send scholarship questions by email?", "What email should I use to contact scholarship staff?"],
    "portal": ["Which portal is used for scholarship applications?", "How do I apply for scholarships online?"],
    "opens": ["What date does the scholarship application open?", "When do scholarship applications start?"],
    "notify": ["What date are awards announced?", "When do students find out about scholarship decisions?"],
    "accept": ["How many days do I have to accept my scholarship?", "When must I accept an award offer?"],
    "max": ["What is the limit on institutional scholarships per student?", "Can I hold three university scholarships at once?"],
    "appeal": ["How many days do I have to appeal?", "What is the deadline for a scholarship appeal?"],
    "enroll": ["How many hours must undergraduates take to receive scholarship funds?", "What is the minimum enrollment for an undergraduate scholarship?"],
}
EVAL_Q2 = {
    "amount": ["What's the dollar value of the {name}?"],
    "gpa": ["Do I need a certain GPA to be considered for the {name}? What is it?"],
    "audience": ["Is the {name} only for certain students? Which ones?"],
    "deadline": ["I keep forgetting, what day is the {name} due?"],
    "requirement": ["Which supporting document goes with a {name} application?"],
    "awards": ["How many winners does the {name} have each year?"],
    "renew": ["Will I keep getting the {name} after my first year?"],
}
EVAL_OFFICE_Q2 = {
    "hours": ["What days and times can I visit the scholarship office?"],
    "email": ["What address do I write to with application questions?"],
    "opens": ["What day does scholarship season start?"],
    "appeal": ["If I lose my scholarship, how much time do I have to appeal?"],
    "enroll": ["How many hours do undergraduates need to be enrolled in to get their scholarship money?"],
    "location": ["Where would I go in person to talk to scholarship staff?"],
}


def answer_for(s, k):
    """Canonical short answer + the key string used for automatic scoring."""
    if k == "amount":
        return f"The {s['name']} provides {s['amount']} per year.", s["amount"]
    if k == "gpa":
        return f"The {s['name']} requires a minimum GPA of {s['gpa']}.", s["gpa"]
    if k == "audience":
        return f"The {s['name']} is open to {s['audience']}.", s["audience"]
    if k == "deadline":
        return f"Applications for the {s['name']} are due {s['deadline']}.", s["deadline"]
    if k == "requirement":
        return f"Applicants for the {s['name']} must submit {s['requirement']}.", s["requirement"]
    if k == "awards":
        return f"{s['awards']} students receive the {s['name']} each year.", s["awards"]
    if k == "renew":
        if s["renewable"]:
            return (f"Yes. The {s['name']} is renewable for up to {s['years']} years if students {s['renewal']}.",
                    "Yes")
        return f"No. The {s['name']} is a one-year award and is not renewable.", "No"


def office_answer(o, k):
    m = {
        "location": (f"The scholarship office is located in {o['location']}.", o["location"]),
        "hours": (f"The office is open {o['hours']}", "Monday through Friday"),
        "phone": (f"You can call the scholarship office at {o['phone']}.", o["phone"]),
        "email": (f"The email address is {o['email']}.", o["email"]),
        "portal": (f"Applications are submitted through the {o['portal']}.", o["portal"]),
        "opens": (f"The {o['application']} opens on {o['application_opens']}.", o["application_opens"]),
        "notify": (f"Award decisions are announced on {o['award_notification']}.", o["award_notification"]),
        "accept": (f"Students must accept an offer within {o['acceptance_window']}.", o["acceptance_window"]),
        "max": (f"A student may hold no more than {o['max_awards']} institutional scholarships at once.", o["max_awards"]),
        "appeal": (f"Appeals must be filed within {o['appeal_window']}.", o["appeal_window"]),
        "enroll": (f"Undergraduate recipients must enroll in at least {o['enrollment_undergrad']}.", o["enrollment_undergrad"]),
    }
    return m[k]


def build_qa(kb, round2=True):
    """Return (sft_rows, eval_rows). round2=False gives the smaller round-1 SFT set (ablation)."""
    o = office_ctx(kb)
    sft, ev = [], []
    for s in kb["scholarships"]:
        for k in FACT_KEYS:
            a, key = answer_for(s, k)
            qs = SFT_Q[k] + (SFT_Q_EXTRA[k] if round2 else [])
            for q in qs:
                sft.append({"question": q.format(**s), "answer": a, "key": key, "fact": f"{s['id']}.{k}"})
            for kind, bank in (("eval_v1", EVAL_Q), ("eval_v2", EVAL_Q2)):
                for q in bank[k]:
                    ev.append({"question": q.format(**s), "answer": a, "key": key, "fact": f"{s['id']}.{k}", "kind": kind})
    for k in SFT_OFFICE_Q:
        a, key = office_answer(o, k)
        for q in SFT_OFFICE_Q[k] + (SFT_OFFICE_Q_EXTRA[k] if round2 else []):
            sft.append({"question": q, "answer": a, "key": key, "fact": f"office.{k}"})
    for kind, bank in (("eval_v1", EVAL_OFFICE_Q), ("eval_v2", EVAL_OFFICE_Q2)):
        for k, qs in bank.items():
            a, key = office_answer(o, k)
            for q in qs:
                ev.append({"question": q, "answer": a, "key": key, "fact": f"office.{k}", "kind": kind})
    return sft, ev


def build_cloze(kb):
    """Fact-completion probes: a prefix taken from familiar wording, the model must produce the value."""
    probes = []
    for s in kb["scholarships"]:
        probes += [
            {"prompt": f"The {s['name']} provides", "key": s["amount"], "fact": f"{s['id']}.amount"},
            {"prompt": f"The {s['name']} requires a cumulative GPA of", "key": s["gpa"], "fact": f"{s['id']}.gpa"},
            {"prompt": f"The deadline to apply for the {s['name']} is", "key": s["deadline"], "fact": f"{s['id']}.deadline"},
            {"prompt": f"The {s['name']} is open to", "key": s["audience"], "fact": f"{s['id']}.audience"},
            {"prompt": f"Applicants for the {s['name']} must submit", "key": s["requirement"],
             "fact": f"{s['id']}.requirement"},
            {"prompt": f"The {s['name']} is given to", "key": s["awards"], "fact": f"{s['id']}.awards"},
        ]
    return probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1728)
    ap.add_argument("--n_docs", type=int, default=2400)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    kb = json.load(open(os.path.join(DATA, "knowledge_base.json")))
    ctx = office_ctx(kb)

    funcs, weights = zip(*DOC_TYPES)
    docs = []
    seen = set()
    while len(docs) < args.n_docs:
        f = rng.choices(funcs, weights=weights)[0]
        d = f(kb, ctx, rng)
        if d in seen:      # no exact duplicates, so val/test can never contain a copy of a train doc
            continue
        seen.add(d)
        docs.append((f.__name__, d))

    rng.shuffle(docs)
    n = len(docs)
    n_val, n_test = int(0.05 * n), int(0.05 * n)
    splits = {"test": docs[:n_test], "val": docs[n_test:n_test + n_val], "train": docs[n_test + n_val:]}
    stats = {}
    for name, ds in splits.items():
        with open(os.path.join(DATA, f"corpus_{name}.txt"), "w") as fh:
            fh.write(f"\n{EOT}\n".join(d for _, d in ds) + f"\n{EOT}\n")
        stats[name] = {"docs": len(ds), "chars": sum(len(d) for _, d in ds),
                       "words": sum(len(d.split()) for _, d in ds)}
    types = {}
    for t, _ in docs:
        types[t] = types.get(t, 0) + 1
    stats["doc_types"] = types

    sft, ev = build_qa(kb, round2=True)
    sft_small, _ = build_qa(kb, round2=False)
    for fname, rows in (("sft_train.jsonl", sft), ("sft_train_round1.jsonl", sft_small), ("qa_eval.jsonl", ev)):
        with open(os.path.join(DATA, fname), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    with open(os.path.join(DATA, "cloze_probe.jsonl"), "w") as fh:
        for r in build_cloze(kb):
            fh.write(json.dumps(r) + "\n")
    stats["sft_pairs"], stats["sft_pairs_round1"] = len(sft), len(sft_small)
    stats["eval_questions"] = {k: sum(r["kind"] == k for r in ev) for k in ("eval_v1", "eval_v2")}
    sft_q = {r["question"].lower() for r in sft}
    assert not any(r["question"].lower() in sft_q for r in ev), "eval question leaked into SFT set"
    json.dump(stats, open(os.path.join(DATA, "dataset_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
