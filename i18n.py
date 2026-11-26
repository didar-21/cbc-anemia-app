"""Every interface string in English and Bangla. Lab terms (RBC, MCV, g/dL) stay in English, as on the report."""
S = {
    'title': ('Anemia stage from a CBC report, without Hb', 'Hb ছাড়াই CBC রিপোর্ট থেকে anemia-র stage'),
    'subtitle': ('Estimates Hb and the WHO anemia stage from the other CBC values',
                 'রিপোর্টের অন্য মানগুলো থেকে Hb আর WHO anemia stage অনুমান করে'),
    'disclaimer': ('<b>Research prototype, not a medical diagnosis.</b> Talk to a doctor about any real report',
                   '<b>Research prototype, not a medical diagnosis.</b> এটা গবেষণার নমুনা, রোগ নির্ণয় নয়। আসল রিপোর্টের জন্য ডাক্তারের সঙ্গে কথা বলুন'),
    'tab_one': ('One report', 'একটি রিপোর্ট'), 'tab_batch': ('Many reports (CSV)', 'অনেক রিপোর্ট (CSV)'),
    'tab_photo': ('From a photo', 'ছবি থেকে'),
    'h_stage': ('stage accuracy', 'stage নির্ভুলতা'), 'h_anemia': ('anemia yes/no', 'anemia হ্যাঁ/না'),
    'h_reports': ('adult reports', 'প্রাপ্তবয়স্কের রিপোর্ট'), 'h_hb': ('Hb inputs', 'Hb input'),
    'step1': ('Type the values, pick an example, or read them from a photo', 'মান টাইপ করুন, উদাহরণ বেছে নিন, বা ছবি থেকে পড়ুন'),
    'step2': ('Press Predict', '"ফলাফল দেখুন" চাপুন'),
    'step3': ('See the stage, the estimated Hb and why, then download the report', 'Stage, অনুমিত Hb আর কারণ দেখুন, তারপর রিপোর্ট ডাউনলোড করুন'),
    'nav': ('Navigation', 'পাতা'), 'nav_one': ('One report', 'একটি রিপোর্ট'), 'nav_batch': ('Many reports (CSV)', 'অনেক রিপোর্ট (CSV)'),
    'nav_photo': ('From a photo', 'ছবি থেকে'), 'nav_about': ('About the model', 'Model সম্পর্কে'),
    'c_model': ('Model', 'Model'), 'c_model_v': ('4-model ensemble', '4-model ensemble'),
    'c_model_s': ('Ridge, SVR, XGBoost, Gaussian process', 'Ridge, SVR, XGBoost, Gaussian process'),
    'c_data': ('Data', 'Data'), 'c_data_v': ('1,018 adult reports', '১,০১৮টি প্রাপ্তবয়স্কের রিপোর্ট'),
    'c_data_s': ('of 1,185 total · 127 labs in Bangladesh', 'মোট ১,১৮৫টির মধ্যে · বাংলাদেশের ১২৭টি ল্যাব'),
    'c_res': ('Researcher', 'গবেষক'), 'c_sup': ('Supervisor', 'তত্ত্বাবধায়ক'),
    'c_dept': ('Dept. of CSE, Daffodil International University', 'CSE বিভাগ, Daffodil International University'),
    'examples': ('Try an example', 'উদাহরণ দেখুন'),
    'ex_n': ('Normal, female', 'স্বাভাবিক, নারী'), 'ex_a': ('Small red cells (microcytic), female', 'ছোট আকারের RBC (Microcytic), নারী'), 'ex_c': ('Full report, male', 'পূর্ণ রিপোর্ট, পুরুষ'),
    'ex_flag': ('Check the Hb printed on the report', 'রিপোর্টে ছাপা Hb যাচাই'), 'clear': ('Clear', 'মুছুন'),
    'sec1': ('Patient and basic CBC', 'রোগী ও মূল CBC'),
    'sec2': ('Optional: differential count, MPV, ESR', 'ঐচ্ছিক: differential count, MPV, ESR'),
    'sec2_help': ('Leave 0 if a value is not on the report. Any value here switches to the 13-input model',
                  'রিপোর্টে না থাকলে 0 রাখুন। এখানে কোনো মান দিলে ১৩-input model ব্যবহার হবে'),
    'sec3': ('Optional: check the printed Hb', 'ঐচ্ছিক: ছাপা Hb যাচাই'),
    'printed_lab': ('Printed Hb on the report, g/dL (only for the check, never used by the model)',
                    'রিপোর্টে ছাপা Hb, g/dL (শুধু যাচাইয়ের জন্য, model এটা ব্যবহার করে না)'),
    'sex': ('Sex', 'লিঙ্গ'), 'Female': ('Female', 'নারী'), 'Male': ('Male', 'পুরুষ'), 'age': ('Age (years)', 'বয়স (বছর)'),
    'typical': ('Typical adult', 'প্রাপ্তবয়স্কের সাধারণ মান'),
    'predict': ('Predict', 'ফলাফল দেখুন'),
    'empty': ('Fill in the report and press Predict. The result appears here',
              'রিপোর্টের মান দিয়ে "ফলাফল দেখুন" চাপুন। ফলাফল এখানে আসবে'),
    'stage_k': ('WHO anemia stage', 'WHO anemia stage'),
    'one_stage': ('One stage: the model is confident', 'একটি stage: model নিশ্চিত'),
    'two_stage': ('Two adjacent stages: the model is not sure, the true stage is most likely one of these',
                  'পাশাপাশি দুটি stage: model নিশ্চিত নয়, আসল stage সম্ভবত এর একটি'),
    'or': ('or', 'অথবা'),
    'est_hb': ('Estimated Hb, typical error', 'অনুমিত Hb, সাধারণ ভুল'),
    'anemia': ('Anemia', 'Anemia'), 'yes': ('yes', 'হ্যাঁ'), 'no': ('no', 'না'), 'prob': ('probability', 'সম্ভাবনা'),
    'inputs_a': ('7 inputs (set A)', '৭টি input (set A)'), 'inputs_c': ('13 inputs (set C)', '১৩টি input (set C)'),
    'cut_f': ('WHO cut-offs for non-pregnant women (g/dL). Grey band = typical error ±{s}',
              'অগর্ভবতী নারীর WHO cut-off (g/dL)। ধূসর অংশ = সাধারণ ভুল ±{s}'),
    'cut_m': ('WHO cut-offs for men (g/dL). Grey band = typical error ±{s}', 'পুরুষের WHO cut-off (g/dL)। ধূসর অংশ = সাধারণ ভুল ±{s}'),
    'printed_vs': ('Printed Hb {p} vs estimated {e} g/dL ({z})', 'ছাপা Hb {p}, অনুমিত {e} g/dL ({z})'),
    'flag': ('<b>Flag:</b> {m}. The printed Hb does not fit the rest of the report, please re-check it',
             '<b>সতর্কতা:</b> {m}। ছাপা Hb রিপোর্টের বাকি মানের সঙ্গে মেলে না, আবার যাচাই করুন'),
    'consistent': ('{m}, consistent with the rest of the report', '{m}, রিপোর্টের বাকি মানের সঙ্গে মেলে'),
    'diff_warn': ('The differential count adds up to {v}%. Please check for a typing error',
                  'Differential count-এর যোগফল {v}%। টাইপের ভুল আছে কিনা দেখুন'),
    't_prob': ('Stage probabilities', 'Stage-এর সম্ভাবনা'), 't_why': ('Why this result?', 'কেন এই ফল?'),
    't_models': ('Each model', 'প্রতিটি model'),
    'shap_cap': ('SHAP, top 5 inputs, in g/dL of estimated Hb. Green pushes Hb up (less anemia), red pushes it down. '
                 'SHAP explains the model, not the cause of anemia',
                 'SHAP, প্রধান ৫টি input, অনুমিত Hb-এর g/dL-এ। সবুজ Hb বাড়ায় (anemia কম), লাল কমায়। '
                 'SHAP model-কে ব্যাখ্যা করে, anemia-র কারণ নয়'),
    'models_cap': ('The final estimate is the mean of these four models', 'চূড়ান্ত অনুমান এই চারটি model-এর গড়'),
    'explaining': ('Explaining…', 'ব্যাখ্যা তৈরি হচ্ছে…'),
    'dl_pdf': ('Download PDF', 'PDF ডাউনলোড'), 'dl_png': ('Download PNG', 'PNG ডাউনলোড'),
    'dl_note': ('The report file is in English', 'রিপোর্ট ফাইলটি ইংরেজিতে'),
    # batch
    'b_intro': ('One row per report. Download the template, fill it in Excel or Google Sheets, save as CSV and upload it',
                'প্রতি সারিতে একটি রিপোর্ট। Template ডাউনলোড করুন, Excel বা Google Sheets-এ পূরণ করে CSV হিসেবে সেভ করে আপলোড করুন'),
    'b_cols': ('Columns: ID, Sex (F or M), Age, RBC, MCV, RDW_CV, WBC, PLT are required. Neut, Lymph, Mono, Eos, MPV, ESR '
               'and Printed_Hb are optional, leave them empty if not on the report',
               'আবশ্যক column: ID, Sex (F বা M), Age, RBC, MCV, RDW_CV, WBC, PLT। Neut, Lymph, Mono, Eos, MPV, ESR '
               'আর Printed_Hb ঐচ্ছিক, রিপোর্টে না থাকলে খালি রাখুন'),
    'b_template': ('Download template CSV', 'Template CSV ডাউনলোড'), 'b_upload': ('Upload CSV', 'CSV আপলোড'),
    'b_bad_file': ('Could not read this file as CSV', 'ফাইলটি CSV হিসেবে পড়া যায়নি'),
    'b_errors': ('{n} rows skipped because of these problems', 'এই সমস্যার কারণে {n}টি সারি বাদ পড়েছে'),
    'b_reports': ('reports', 'রিপোর্ট'), 'b_anemia': ('with anemia', 'anemia আছে'),
    'b_flags': ('printed Hb flagged', 'ছাপা Hb সতর্কতা'),
    'b_flag_list': ('Reports whose printed Hb does not fit the rest of the report', 'যেসব রিপোর্টের ছাপা Hb বাকি মানের সঙ্গে মেলে না'),
    'b_all': ('All results', 'সব ফলাফল'), 'b_dl': ('Download results CSV', 'ফলাফল CSV ডাউনলোড'),
    'b_none': ('No row could be used', 'কোনো সারি ব্যবহার করা যায়নি'),
    # photo
    'p_intro': ('Upload a sharp, straight photo or scan of one CBC report. The app reads what it can and fills the form. '
                'Phone photos are often read only in part, so always check the values',
                'একটি CBC রিপোর্টের পরিষ্কার, সোজা ছবি বা scan আপলোড করুন। App যতটা পারে পড়ে form পূরণ করবে। '
                'মোবাইলের ছবি প্রায়ই আংশিক পড়া হয়, তাই মানগুলো সবসময় মিলিয়ে নিন'),
    'p_hb': ('Hb read from the photo goes only into the printed-Hb check, never into the model. '
             'MCH, MCHC, HCT and RDW-SD are ignored',
             'ছবি থেকে পড়া Hb শুধু ছাপা Hb যাচাইয়ে যায়, model-এ কখনো নয়। MCH, MCHC, HCT আর RDW-SD বাদ দেওয়া হয়'),
    'p_privacy': ('The photo is read on the server and not saved. Crop out the patient name if you can',
                  'ছবিটি server-এ পড়া হয়, সংরক্ষণ করা হয় না। সম্ভব হলে রোগীর নাম কেটে দিন'),
    'p_upload': ('Upload a report photo', 'রিপোর্টের ছবি আপলোড'), 'p_read': ('Read photo and fill the form', 'ছবি পড়ে form পূরণ করুন'),
    'p_found': ('Read from the photo', 'ছবি থেকে পড়া মান'),
    'p_missing': ('Not found, please type these in the "One report" page: {v}', 'পাওয়া যায়নি, "একটি রিপোর্ট" পাতায় টাইপ করুন: {v}'),
    'p_ok': ('All required values were found. Check them against the photo, then press Predict in the "One report" page',
             'সব আবশ্যক মান পাওয়া গেছে। ছবির সঙ্গে মিলিয়ে "একটি রিপোর্ট" পাতায় "ফলাফল দেখুন" চাপুন'),
    'p_partial': ('The form is partly filled. Open the "One report" page, add the missing values and press Predict',
                  'Form আংশিক পূরণ হয়েছে। "একটি রিপোর্ট" পাতায় বাকি মান দিয়ে "ফলাফল দেখুন" চাপুন'),
    'p_fail': ('Could not read the photo: {e}', 'ছবি পড়া যায়নি: {e}'),
    'p_text': ('Text the app read', 'App যে লেখা পড়েছে'),
    # about / footer
    'about': ('About this model', 'এই model সম্পর্কে'),
    'about_md': (
        '- **Data:** 1,018 adult (18+) CBC reports with Hb, RBC and MCV, out of 1,185 OCR-digitised reports in total, from 127 Bangladeshi laboratories\n'
        '- **Model:** mean of Ridge, SVR, XGBoost and a Gaussian process, which estimates Hb and maps it to the WHO stage\n'
        '- **Cross-validated results:** stage accuracy 84.3% (macro-F1 0.825); anemia yes/no accuracy 92.5% '
        '(sensitivity 0.949, specificity 0.883, AUC 0.977); Hb error 0.375 g/dL on average; 81.3% on a laboratory '
        'the model never saw\n'
        '- **Never used as input:** Hb, MCH, MCHC, HCT and RDW-SD\n'
        '- **Limits:** adults (18+) only; pregnancy is not handled; values outside the training range are less reliable',
        '- **Data:** বাংলাদেশের ১২৭টি ল্যাবের মোট ১,১৮৫টি OCR করা রিপোর্টের মধ্যে ১,০১৮টি প্রাপ্তবয়স্কের (১৮+) CBC রিপোর্ট, যেখানে Hb, RBC ও MCV আছে\n'
        '- **Model:** Ridge, SVR, XGBoost আর Gaussian process-এর গড়; এটা Hb অনুমান করে WHO stage-এ রূপান্তর করে\n'
        '- **Cross-validation ফলাফল:** stage accuracy 84.3% (macro-F1 0.825); anemia হ্যাঁ/না accuracy 92.5% '
        '(sensitivity 0.949, specificity 0.883, AUC 0.977); Hb-এর গড় ভুল 0.375 g/dL; model আগে দেখেনি এমন ল্যাবে 81.3%\n'
        '- **Input হিসেবে কখনো ব্যবহার হয় না:** Hb, MCH, MCHC, HCT আর RDW-SD\n'
        '- **সীমাবদ্ধতা:** শুধু প্রাপ্তবয়স্ক (১৮+); গর্ভাবস্থা বিবেচনা করা হয় না; training-এর সীমার বাইরের মান কম নির্ভরযোগ্য'),
    'footer': ('Thesis project · Daffodil International University, Dept. of CSE · Supervisor: Md Masum Billah  \n'
               'Research prototype, not a medical diagnosis. Hb, MCH, MCHC, HCT and RDW-SD are never used as input',
               'থিসিস প্রকল্প · Daffodil International University, Dept. of CSE · Supervisor: Md Masum Billah  \n'
               'Research prototype, not a medical diagnosis. Hb, MCH, MCHC, HCT আর RDW-SD কখনো input হিসেবে ব্যবহার হয় না'),
}
STAGE_BN = {'Normal': 'স্বাভাবিক', 'Mild': 'মৃদু', 'Moderate': 'মাঝারি', 'Severe': 'তীব্র'}


def t(key, lang, **kw):
    en, bn = S[key]
    return (bn if lang == 'bn' else en).format(**kw)


def stage(name, lang):
    return STAGE_BN[name] if lang == 'bn' else name
