"""Every value the three models need: how to ask for it, and what counts as usual.

Blood ranges are adult ranges from the American Board of Internal Medicine list
(January 2025), with men's and women's ranges joined into one. Blood urea is the
listed urea nitrogen range (8-20 mg/dL) converted to urea. Voice ranges are not
medical ranges: they come from the healthy recordings in the dataset.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Number:
    key: str
    column: str
    label: str
    about: str
    unit: str
    low: float          # lowest and highest value the box accepts
    high: float
    step: float
    decimals: int = 0
    usual: tuple | None = None


@dataclass(frozen=True)
class Choice:
    key: str
    column: str
    label: str
    about: str
    options: dict       # what people see -> the code used in training
    flagged: tuple = () # options that count as outside usual
    judged: bool = False


@dataclass(frozen=True)
class Section:
    title: str
    fields: tuple
    note: str = ""


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    intro: str
    disease: str
    doctor: str
    sections: tuple
    samples: dict = field(default_factory=dict)
    range_word: str = "usual"
    model_note: str = ""

    @property
    def fields(self):
        return [f for s in self.sections for f in s.fields]


GRADES = {str(n): n for n in range(6)}
ABOVE_ZERO = ("1", "2", "3", "4", "5")

KIDNEY = Check(
    key="kidney",
    title="Kidney check",
    intro="Uses 24 values from a urine test, a blood test and medical history.",
    disease="chronic kidney disease",
    doctor="a kidney doctor (nephrologist)",
    sections=(
        Section("Patient", (
            Number("age", "age", "Age", "", "years", 1, 120, 1),
            Number("bp", "bp", "Diastolic pressure", "The lower blood pressure number, like the 80 in 120/80.", "mm Hg", 40, 200, 1, usual=(60, 80)),
        )),
        Section("Blood test", (
            Number("sc", "sc", "Creatinine", "Waste from muscles. Healthy kidneys filter it out.", "mg/dL", 0.1, 80.0, 0.1, 1, (0.5, 1.3)),
            Number("bu", "bu", "Blood urea", "Waste from protein. Healthy kidneys filter it out.", "mg/dL", 1, 400, 1, usual=(17, 43)),
            Number("hemo", "hemo", "Hemoglobin", "Carries oxygen in the blood.", "g/dL", 1.0, 25.0, 0.1, 1, (12.0, 18.0)),
            Number("pcv", "pcv", "Packed cell volume", "Share of blood made up of red cells.", "%", 5, 70, 1, usual=(37, 50)),
            Number("rc", "rc", "Red blood cells", "How many red cells are in the blood.", "million/µL", 1.0, 10.0, 0.1, 1, (4.2, 5.9)),
            Number("wc", "wc", "White blood cells", "Cells that fight infection.", "per µL", 1000, 30000, 100, usual=(4000, 11000)),
            Number("bgr", "bgr", "Blood sugar, random", "Sugar in the blood at any time of day.", "mg/dL", 20, 500, 1, usual=(70, 140)),
            Number("sod", "sod", "Sodium", "Salt level, balanced by the kidneys.", "mEq/L", 50, 200, 1, usual=(136, 145)),
            Number("pot", "pot", "Potassium", "Keeps the heart and muscles working.", "mEq/L", 1.0, 50.0, 0.1, 1, (3.5, 5.0)),
        )),
        Section("Urine test", (
            Choice("al", "al", "Albumin in urine", "Protein leaking through the kidneys. 0 is usual.", GRADES, ABOVE_ZERO, True),
            Choice("su", "su", "Sugar in urine", "Sugar passing into urine. 0 is usual.", GRADES, ABOVE_ZERO, True),
            Choice("sg", "sg", "Specific gravity", "How concentrated the urine is.",
                   {"1.005": 0, "1.010": 1, "1.015": 2, "1.020": 3, "1.025": 4}),
            Choice("rbc", "rbc", "Red blood cells in urine", "How they look under a microscope.", {"Normal": 1, "Abnormal": 0}, ("Abnormal",), True),
            Choice("pc", "pc", "Pus cells", "White cells that can point to infection.", {"Normal": 1, "Abnormal": 0}, ("Abnormal",), True),
            Choice("pcc", "pcc", "Pus cell clumps", "Pus cells stuck together.", {"Not present": 0, "Present": 1}, ("Present",), True),
            Choice("ba", "ba", "Bacteria", "Germs seen in the sample.", {"Not present": 0, "Present": 1}, ("Present",), True),
        )),
        Section("Medical history", (
            Choice("htn", "htn", "High blood pressure", "Diagnosed by a doctor.", {"No": 0, "Yes": 1}),
            # The raw data has stray spellings of yes/no, so training gave these two other codes.
            Choice("dm", "dm", "Diabetes", "Diagnosed by a doctor.", {"No": 3, "Yes": 4}),
            Choice("cad", "cad", "Heart artery disease", "Narrowed heart arteries.", {"No": 1, "Yes": 2}),
            Choice("ane", "ane", "Anemia", "Too few healthy red cells.", {"No": 0, "Yes": 1}),
            Choice("pe", "pe", "Swollen feet or ankles", "Doctors call this pedal edema.", {"No": 0, "Yes": 1}),
            Choice("appet", "appet", "Appetite", "How well the person is eating.", {"Good": 0, "Poor": 1}),
        )),
    ),
    samples={
        "Kidney disease patient": dict(
            age=65, bp=90, sg="1.015", al="4", su="0", rbc="Abnormal", pc="Abnormal", pcc="Present", ba="Not present",
            bgr=150, bu=55, sc=1.8, sod=135, pot=4.8, hemo=10.5, pcv=32, wc=9200, rc=3.8,
            htn="Yes", dm="Yes", cad="No", appet="Poor", pe="Yes", ane="Yes"),
        "Healthy patient": dict(
            age=23, bp=80, sg="1.025", al="0", su="0", rbc="Normal", pc="Normal", pcc="Not present", ba="Not present",
            bgr=70, bu=36, sc=1.0, sod=150, pot=4.6, hemo=17.0, pcv=52, wc=9800, rc=5.0,
            htn="No", dm="No", cad="No", appet="Good", pe="No", ane="No"),
    },
)

LIVER = Check(
    key="liver",
    title="Liver check",
    intro="Uses 10 values: age, sex and a liver function blood test.",
    disease="liver disease",
    doctor="a liver doctor (hepatologist)",
    model_note="This model is weak at recognising healthy people: it got only 6 of 34 right in testing.",
    sections=(
        Section("Patient", (
            Number("age", "Age", "Age", "", "years", 1, 120, 1),
            Choice("gender", "Gender", "Sex", "As recorded on the lab report.", {"Female": 0, "Male": 1}),
        )),
        Section("Liver function test", (
            Number("tb", "Total_Bilirubin", "Total bilirubin", "Yellow waste the liver clears. High levels cause jaundice.", "mg/dL", 0.1, 100.0, 0.1, 1, (0.3, 1.0)),
            Number("db", "Direct_Bilirubin", "Direct bilirubin", "Bilirubin the liver has already processed.", "mg/dL", 0.1, 50.0, 0.1, 1, (0.1, 0.3)),
            Number("alt", "Alamine_Aminotransferase", "ALT (SGPT)", "Enzyme that leaks out of damaged liver cells.", "U/L", 1, 2500, 1, usual=(10, 40)),
            Number("ast", "Aspartate_Aminotransferase", "AST (SGOT)", "Enzyme found in liver and muscle cells.", "U/L", 1, 5000, 1, usual=(10, 40)),
            Number("alp", "Alkaline_Phosphotase", "ALP", "Enzyme that rises when bile can't drain well.", "U/L", 10, 2500, 1, usual=(30, 120)),
            Number("tp", "Total_Protiens", "Total protein", "All the protein in the blood.", "g/dL", 1.0, 15.0, 0.1, 1, (5.5, 9.0)),
            Number("alb", "Albumin", "Albumin", "The main blood protein, made by the liver.", "g/dL", 0.5, 10.0, 0.1, 1, (3.5, 5.5)),
            Number("ag", "Albumin_and_Globulin_Ratio", "Albumin to globulin ratio", "Balance between two groups of blood proteins.", "", 0.1, 5.0, 0.05, 2, (1.0, 2.5)),
        )),
    ),
    samples={
        "Liver disease patient": dict(age=55, gender="Male", tb=2.5, db=0.9, alp=280, alt=120, ast=150, tp=6.2, alb=2.8, ag=0.82),
        "Healthy patient": dict(age=35, gender="Female", tb=0.7, db=0.2, alp=175, alt=28, ast=32, tp=7.5, alb=4.2, ag=1.27),
    },
)

PARKINSONS = Check(
    key="parkinsons",
    title="Parkinson's check",
    intro="Uses 22 measurements that voice software takes from a short recording.",
    disease="Parkinson's disease",
    doctor="a brain and nerve doctor (neurologist)",
    range_word="typical",
    sections=(
        Section("Pitch", (
            Number("fo", "MDVP:Fo(Hz)", "Average pitch (Fo)", "How high or low the voice is.", "Hz", 50.0, 400.0, 1.0, 1),
            Number("fhi", "MDVP:Fhi(Hz)", "Highest pitch (Fhi)", "The top pitch in the recording.", "Hz", 60.0, 700.0, 1.0, 1),
            Number("flo", "MDVP:Flo(Hz)", "Lowest pitch (Flo)", "The bottom pitch in the recording.", "Hz", 40.0, 400.0, 1.0, 1),
        )),
        Section("Pitch steadiness", (
            Number("jit", "MDVP:Jitter(%)", "Jitter", "How much pitch wobbles from one vibration to the next.", "", 0.0, 1.0, 0.001, 5),
            Number("jabs", "MDVP:Jitter(Abs)", "Jitter, absolute", "The same wobble, measured in seconds.", "s", 0.0, 0.01, 0.00001, 6),
            Number("rap", "MDVP:RAP", "RAP", "Pitch wobble averaged over 3 vibrations.", "", 0.0, 0.5, 0.001, 5),
            Number("ppq", "MDVP:PPQ", "PPQ", "Pitch wobble averaged over 5 vibrations.", "", 0.0, 0.5, 0.001, 5),
            Number("ddp", "Jitter:DDP", "DDP", "Three times RAP, another way to count it.", "", 0.0, 0.5, 0.001, 5),
        )),
        Section("Loudness steadiness", (
            Number("shi", "MDVP:Shimmer", "Shimmer", "How much loudness wobbles from one vibration to the next.", "", 0.0, 1.0, 0.001, 5),
            Number("shdb", "MDVP:Shimmer(dB)", "Shimmer in decibels", "The same wobble on the decibel scale.", "dB", 0.0, 5.0, 0.01, 3),
            Number("apq3", "Shimmer:APQ3", "APQ3", "Loudness wobble averaged over 3 vibrations.", "", 0.0, 0.5, 0.001, 5),
            Number("apq5", "Shimmer:APQ5", "APQ5", "Loudness wobble averaged over 5 vibrations.", "", 0.0, 0.5, 0.001, 5),
            Number("apq", "MDVP:APQ", "APQ", "Loudness wobble averaged over 11 vibrations.", "", 0.0, 0.5, 0.001, 5),
            Number("dda", "Shimmer:DDA", "DDA", "Three times APQ3, another way to count it.", "", 0.0, 1.0, 0.001, 5),
        )),
        Section("Noise and complexity", (
            Number("nhr", "NHR", "Noise to tone (NHR)", "Breathy noise compared with clear tone.", "", 0.0, 1.0, 0.001, 5),
            Number("hnr", "HNR", "Tone to noise (HNR)", "Clear tone compared with noise. Higher is clearer.", "dB", 0.0, 50.0, 0.1, 2),
            Number("rpde", "RPDE", "RPDE", "How irregular the vocal cord vibration is.", "", 0.0, 1.0, 0.01, 4),
            Number("dfa", "DFA", "DFA", "How the voice noise is spread over time.", "", 0.0, 1.5, 0.01, 4),
            Number("sp1", "spread1", "Spread 1", "Pitch variation, first measure.", "", -10.0, 0.0, 0.1, 3),
            Number("sp2", "spread2", "Spread 2", "Pitch variation, second measure.", "", -1.0, 1.0, 0.01, 3),
            Number("d2", "D2", "D2", "How complex the voice signal is.", "", 0.0, 6.0, 0.1, 3),
            Number("ppe", "PPE", "PPE", "How unpredictable the pitch is.", "", 0.0, 1.0, 0.01, 4),
        )),
    ),
    # Two real recordings from the dataset: phon_R01_S01_1 and phon_R01_S07_1.
    samples={
        "Parkinson's voice": dict(
            fo=119.992, fhi=157.302, flo=74.997, jit=0.00784, jabs=0.00007, rap=0.0037, ppq=0.00554, ddp=0.01109,
            shi=0.04374, shdb=0.426, apq3=0.02182, apq5=0.0313, apq=0.02971, dda=0.06545, nhr=0.02211, hnr=21.033,
            rpde=0.414783, dfa=0.815285, sp1=-4.813031, sp2=0.266482, d2=2.301442, ppe=0.284654),
        "Healthy voice": dict(
            fo=197.076, fhi=206.896, flo=192.055, jit=0.00289, jabs=0.00001, rap=0.00166, ppq=0.00168, ddp=0.00498,
            shi=0.01098, shdb=0.097, apq3=0.00563, apq5=0.0068, apq=0.00802, dda=0.01689, nhr=0.00339, hnr=26.775,
            rpde=0.422229, dfa=0.741367, sp1=-7.3483, sp2=0.177551, d2=1.743867, ppe=0.085569),
    },
)
