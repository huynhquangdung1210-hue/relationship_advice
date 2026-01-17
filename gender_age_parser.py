import pandas as pd
import re
import itertools

def extract_age_gender(title):
    # This regex matches either M23/F14 or 23M/14F anywhere in the title
    matches = re.findall(r'([MFmf])(\d{1,2})|(\d{1,2})([MFmf])', title)
    
    def parse_match(match):
        # Extract gender and age from tuples based on which groups are filled
        if match[0] and match[1]:
            return match[0].upper(), int(match[1])
        elif match[2] and match[3]:
            return match[3].upper(), int(match[2])
        else:
            return None, None
    
    try:
        parsed = [parse_match(m) for m in matches if parse_match(m) != (None, None)]
        
        if len(parsed) == 0:
            return None, None, None, None
        elif len(parsed) == 1:
            gender1, age1 = parsed[0]
            return gender1, age1, None, None
        else:
            # Find the pair of ages closest to each other
            closest_pair = min(itertools.combinations(parsed, 2), key=lambda pair: abs(pair[0][1] - pair[1][1]))
            (gender1, age1), (gender2, age2) = closest_pair
            return gender1, age1, gender2, age2
    
    except Exception as e:
        print("Error parsing title:", title)
        print("Matches found:", matches)
        print("Exception:", e)
        return None, None, None, None

# Load dataframe
df = pd.read_csv('relationship_advice_submissions.csv')

# Initialize new columns
df['gender_person_1'] = None
df['age_person_1'] = None
df['gender_person_2'] = None
df['age_person_2'] = None

for i, title in enumerate(df['title']):
    gender1, age1, gender2, age2 = extract_age_gender(title)
    df.at[i, 'gender_person_1'] = gender1
    df.at[i, 'age_person_1'] = age1
    df.at[i, 'gender_person_2'] = gender2
    df.at[i, 'age_person_2'] = age2

    if (i + 1) % 100000 == 0:
        print(f'Processed {i + 1} entries')

df.to_csv('relationship_advice_submissions_parsed1.csv', index=False)
