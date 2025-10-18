import re

import re

def fix_commas(s):
    """
    Keep commas only when:
    1. Adjacent to digits
    2. Before the last uppercase letter in the string
    Remove all other commas.
    """
    # Find the position of the last uppercase letter
    last_upper_pos = -1
    for i in range(len(s) - 1, -1, -1):
        if s[i].isupper():
            last_upper_pos = i
            break
    
    # Find the comma before the last uppercase letter (if exists)
    comma_before_last_upper_pos = -1
    if last_upper_pos > 0:
        for i in range(last_upper_pos - 1, -1, -1):
            if s[i] == ',':
                comma_before_last_upper_pos = i
                break
    
    result = []
    for i, char in enumerate(s):
        if char == ',':
            # Keep comma if:
            # 1. Adjacent to a digit
            has_digit_before = i > 0 and s[i-1].isdigit()
            has_digit_after = i < len(s) - 1 and s[i+1].isdigit()
            
            # 2. It's the comma before the last uppercase letter
            is_before_last_upper = (i == comma_before_last_upper_pos)
            
            if has_digit_before or has_digit_after or is_before_last_upper:
                result.append(',')
            else:
                # Skip this comma
                pass
        else:
            result.append(char)
    
    # Clean up spaces
    output = ''.join(result)
    output = re.sub(r'\s*,\s*', ',', output)  # Normalize spaces around commas
    output = re.sub(r'\s+', ' ', output)  # Collapse multiple spaces
    output = output.strip()
    
    return output

print(fix_commas("BBC News,9,Global reputation, high standards,9,Transparent sourcing,9,Long-standing, consistent quality,9,Broad, in-depth coverage,8,Up-to-date, prompt,8,Fair, balanced reporting,9,Clear, accessible writing,9,High standards, strong principles,9,Inclusive, diverse range,9"))