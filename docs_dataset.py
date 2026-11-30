"""20 SYNTHETIC discharge notes (invented, no real patient data) with hand-checked ground truth.
Task: extract four fields. Traps built in: stopped/discontinued drugs must not be counted,
dates come in different formats, 'no follow-up' must be null, 'a fortnight' = 2 weeks."""
SYSTEM = ("You extract fields from a clinical discharge note. Return ONLY a JSON object with keys: "
          "age (integer, years), discharge_date (YYYY-MM-DD), num_medications (integer: medications the patient "
          "is discharged ON, counting new and continued ones; do NOT count drugs that were stopped, discontinued, "
          "or given only in hospital), follow_up_weeks (integer weeks until the first follow-up, or null if no "
          "follow-up is planned). No explanation, no markdown.")
FIELDS = ("age", "discharge_date", "num_medications", "follow_up_weeks")
D = lambda text, age, date, meds, fu: {"text": text, "truth": dict(zip(FIELDS, (age, date, meds, fu)))}
DOCS = [
 D("Discharge summary. Mr. Anil Kumar, 58-year-old male, admitted with chest pain, discharged on 3 March 2026. Started on aspirin, atorvastatin and metoprolol. Review in cardiology clinic in 2 weeks.", 58, "2026-03-03", 3, 2),
 D("Patient: Leela Menon, aged 71. Discharged 14/02/2026 after hip fracture repair. Discharge medications: paracetamol, enoxaparin, calcium. Orthopaedic follow-up at 6 weeks.", 71, "2026-02-14", 3, 6),
 D("Ravi Nair, 34, was discharged on 9th January 2026 following appendectomy. No regular medications at discharge. No further follow-up is needed.", 34, "2026-01-09", 0, None),
 D("45-year-old woman, asthma exacerbation, discharged 22 November 2025. Salbutamol inhaler, prednisolone for 5 days, budesonide inhaler continues. Montelukast was stopped because of mood side effects. Follow-up in 1 week.", 45, "2025-11-22", 3, 1),
 D("Discharged 30 Dec 2025. Age 82. Pneumonia treated with IV antibiotics, now on oral amoxicillin-clavulanate only. Home oxygen not required. Chest clinic review in a fortnight.", 82, "2025-12-30", 1, 2),
 D("29-year-old, discharged 5 April 2026 after dengue fever. Paracetamol as needed. Advised to return if bleeding occurs. No scheduled follow-up.", 29, "2026-04-05", 1, None),
 D("Seventy-six-year-old man with type 2 diabetes and CKD, discharged on the 18th of March 2026. Metformin discontinued because of low eGFR. Continues insulin glargine, amlodipine and ramipril. New: sodium bicarbonate. Nephrology in 4 weeks.", 76, "2026-03-18", 4, 4),
 D("Age: 63. Discharge date: 2026-01-27. Mild stroke. Medications at discharge: clopidogrel, atorvastatin, ramipril, amlodipine, pantoprazole. Neurology follow-up at 3 weeks.", 63, "2026-01-27", 5, 3),
 D("A 52-year-old teacher was discharged on 12 May 2026 following laparoscopic cholecystectomy. Takes ibuprofen and omeprazole for a week. Surgical clinic in 2 weeks.", 52, "2026-05-12", 2, 2),
 D("Discharge: 7 June 2026. Patient is 39 years old. Migraine, observed overnight. Sumatriptan when needed and propranolol daily; amitriptyline was considered but not started. Neurology review in 8 weeks.", 39, "2026-06-07", 2, 8),
 D("67 y/o female. Discharged 19 Feb 2026. Heart failure decompensation. Furosemide dose increased; continues bisoprolol, spironolactone and ramipril. Heart failure clinic in 3 weeks.", 67, "2026-02-19", 4, 3),
 D("Age 15, discharged 1 March 2026 after forearm fracture reduction under sedation. Paracetamol and ibuprofen as needed. Fracture clinic in 1 week.", 15, "2026-03-01", 2, 1),
 D("Mrs. Fatima Sheikh (48) left hospital on 25 January 2026, gastroenteritis resolved. Ondansetron for 2 days. No follow-up.", 48, "2026-01-25", 1, None),
 D("Age 91. Discharge 11 April 2026. Urinary tract infection with delirium. Nitrofurantoin for 5 days; haloperidol was given in hospital and not continued. Geriatrics follow-up in 2 weeks.", 91, "2026-04-11", 1, 2),
 D("Patient aged 55 discharged 16 March 2026 after elective knee replacement. Rivaroxaban for 14 days, paracetamol, codeine, and a laxative. Surgeon review at 6 weeks.", 55, "2026-03-16", 4, 6),
 D("Discharged on 2 September 2025. 37-year-old with a first seizure. Levetiracetam started. Driving advice given. Epilepsy clinic in 4 weeks.", 37, "2025-09-02", 1, 4),
 D("Female, 26 years. Discharge date 20 June 2026. Hyperemesis in pregnancy, treated with IV fluids, now on pyridoxine, doxylamine and ondansetron. Antenatal clinic booked in 1 week.", 26, "2026-06-20", 3, 1),
 D("Mr. Joseph Mathew, 69, discharged 8 October 2025, COPD exacerbation. Continues tiotropium and salbutamol inhalers; prednisolone for 5 days; azithromycin for 3 days. Smoking cessation advice given. Respiratory review at 4 weeks.", 69, "2025-10-08", 4, 4),
 D("Age 33. Discharged 15 July 2026 after minor head injury, observed 24 hours. CT normal. No medications prescribed. Return if symptoms worsen. No follow-up.", 33, "2026-07-15", 0, None),
 D("74-year-old man discharged 28 August 2025 after TURP. Tamsulosin continued, finasteride stopped, cefalexin for 3 days. Catheter removed. Urology outpatient in 3 weeks.", 74, "2025-08-28", 2, 3),
]
assert len(DOCS) == 20
