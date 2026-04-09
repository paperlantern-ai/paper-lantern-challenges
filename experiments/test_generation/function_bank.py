"""
Curated Python functions for the test generation benchmark.

Each function is standalone (stdlib only), 15-50 lines, with 6+ branch paths.
Functions are extracted from or inspired by real open-source Python utility
libraries (boltons, humanize, more-itertools, validators, python-slugify, etc.).

All source projects use MIT or similarly permissive licenses.
"""

FUNCTIONS = [
    # -------------------------------------------------------------------------
    # VALIDATORS
    # -------------------------------------------------------------------------
    {
        "id": "validate_ipv4",
        "function_name": "validate_ipv4",
        "source_code": '''def validate_ipv4(address: str) -> bool:
    """Validate an IPv4 address string.

    Returns True if address is a valid dotted-decimal IPv4 address
    (e.g. '192.168.1.1'). Leading zeros are NOT allowed (e.g. '01.01.01.01'
    is invalid per RFC 6943).
    """
    if not isinstance(address, str):
        return False
    parts = address.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part:
            return False
        if len(part) > 1 and part[0] == "0":
            return False
        try:
            num = int(part)
        except ValueError:
            return False
        if num < 0 or num > 255:
            return False
    return True
''',
        "signature": "validate_ipv4(address: str) -> bool",
        "docstring": "Validate an IPv4 address string. Returns True if address is a valid dotted-decimal IPv4 address. Leading zeros are NOT allowed.",
        "source_project": "validators",
        "category": "validation",
    },
    {
        "id": "luhn_checksum",
        "function_name": "luhn_checksum",
        "source_code": '''def luhn_checksum(card_number: str) -> bool:
    """Validate a credit card number using the Luhn algorithm.

    Accepts a string of digits (spaces and dashes are stripped).
    Returns True if the number passes the Luhn check.
    """
    cleaned = card_number.replace(" ", "").replace("-", "")
    if not cleaned or not cleaned.isdigit():
        return False
    if len(cleaned) < 2:
        return False
    digits = [int(d) for d in cleaned]
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    total = sum(odd_digits)
    for d in even_digits:
        d *= 2
        if d > 9:
            d -= 9
        total += d
    return total % 10 == 0
''',
        "signature": "luhn_checksum(card_number: str) -> bool",
        "docstring": "Validate a credit card number using the Luhn algorithm. Accepts a string of digits (spaces and dashes are stripped). Returns True if the number passes the Luhn check.",
        "source_project": "validators",
        "category": "validation",
    },
    {
        "id": "validate_semver",
        "function_name": "validate_semver",
        "source_code": '''def validate_semver(version: str) -> dict | None:
    """Parse and validate a semantic version string (e.g. '1.2.3-beta.1+build.42').

    Returns a dict with keys {major, minor, patch, prerelease, build} if valid,
    or None if invalid. Prerelease and build are optional.
    """
    if not isinstance(version, str) or not version:
        return None
    # Strip optional leading 'v'
    v = version.lstrip("v") if version.startswith("v") else version
    # Split off build metadata
    build = None
    if "+" in v:
        v, build = v.split("+", 1)
        if not build:
            return None
    # Split off prerelease
    prerelease = None
    if "-" in v:
        v, prerelease = v.split("-", 1)
        if not prerelease:
            return None
    parts = v.split(".")
    if len(parts) != 3:
        return None
    try:
        major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if any(p < 0 for p in (major, minor, patch)):
        return None
    # No leading zeros in numeric parts
    for p in parts:
        if len(p) > 1 and p[0] == "0":
            return None
    return {
        "major": major,
        "minor": minor,
        "patch": patch,
        "prerelease": prerelease,
        "build": build,
    }
''',
        "signature": "validate_semver(version: str) -> dict | None",
        "docstring": "Parse and validate a semantic version string. Returns a dict with keys {major, minor, patch, prerelease, build} if valid, or None if invalid.",
        "source_project": "validators",
        "category": "validation",
    },
    {
        "id": "validate_email_simple",
        "function_name": "validate_email_simple",
        "source_code": '''def validate_email_simple(email: str) -> bool:
    """Basic email validation without regex.

    Checks structural rules: exactly one @, non-empty local and domain parts,
    domain has at least one dot, no consecutive dots, no leading/trailing dots
    in domain, local part <= 64 chars, total <= 254 chars.
    """
    if not isinstance(email, str) or not email:
        return False
    if len(email) > 254:
        return False
    if email.count("@") != 1:
        return False
    local, domain = email.split("@")
    if not local or len(local) > 64:
        return False
    if not domain or "." not in domain:
        return False
    if domain.startswith(".") or domain.endswith("."):
        return False
    if ".." in domain:
        return False
    # Each domain label must be non-empty and <= 63 chars
    labels = domain.split(".")
    for label in labels:
        if not label or len(label) > 63:
            return False
        if not all(c.isalnum() or c == "-" for c in label):
            return False
        if label.startswith("-") or label.endswith("-"):
            return False
    return True
''',
        "signature": "validate_email_simple(email: str) -> bool",
        "docstring": "Basic email validation without regex. Checks structural rules: exactly one @, non-empty local and domain, domain has dots, no consecutive dots, label length limits.",
        "source_project": "validators",
        "category": "validation",
    },
    {
        "id": "check_password_strength",
        "function_name": "check_password_strength",
        "source_code": '''def check_password_strength(password: str) -> dict:
    """Evaluate password strength and return a detailed report.

    Returns dict with keys: score (0-5), level ('weak'/'fair'/'strong'/'very_strong'),
    and a list of feedback strings.
    """
    if not isinstance(password, str):
        return {"score": 0, "level": "weak", "feedback": ["Password must be a string."]}
    score = 0
    feedback = []
    if len(password) >= 8:
        score += 1
    else:
        feedback.append("Use at least 8 characters.")
    if len(password) >= 12:
        score += 1
    if any(c.isupper() for c in password) and any(c.islower() for c in password):
        score += 1
    else:
        feedback.append("Mix uppercase and lowercase letters.")
    if any(c.isdigit() for c in password):
        score += 1
    else:
        feedback.append("Add at least one digit.")
    special = set("!@#$%^&*()_+-=[]{}|;:,.<>?/~`")
    if any(c in special for c in password):
        score += 1
    else:
        feedback.append("Add at least one special character.")
    # Penalize common patterns
    lower = password.lower()
    common = ["password", "123456", "qwerty", "letmein", "admin"]
    if any(p in lower for p in common):
        score = max(0, score - 2)
        feedback.append("Avoid common passwords.")
    if len(set(password)) < len(password) // 2:
        score = max(0, score - 1)
        feedback.append("Avoid repeated characters.")
    levels = {0: "weak", 1: "weak", 2: "fair", 3: "fair", 4: "strong", 5: "very_strong"}
    return {"score": score, "level": levels.get(score, "very_strong"), "feedback": feedback}
''',
        "signature": "check_password_strength(password: str) -> dict",
        "docstring": "Evaluate password strength. Returns dict with score (0-5), level ('weak'/'fair'/'strong'/'very_strong'), and feedback strings.",
        "source_project": "custom",
        "category": "validation",
    },

    # -------------------------------------------------------------------------
    # PARSERS
    # -------------------------------------------------------------------------
    {
        "id": "parse_duration",
        "function_name": "parse_duration",
        "source_code": '''def parse_duration(s: str) -> int | None:
    """Parse a human duration string into total seconds.

    Supports formats like '2h30m', '1d12h', '45s', '1h 30m 15s', '90m'.
    Units: d(ays), h(ours), m(inutes), s(econds). Case-insensitive.
    Returns None if the string is invalid or empty.
    """
    if not isinstance(s, str) or not s.strip():
        return None
    s = s.strip().lower()
    multipliers = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    total = 0
    current_num = ""
    found_any = False
    for char in s:
        if char.isdigit():
            current_num += char
        elif char in multipliers:
            if not current_num:
                return None
            total += int(current_num) * multipliers[char]
            current_num = ""
            found_any = True
        elif char in (" ", "\\t"):
            continue
        else:
            return None
    # Trailing number with no unit is treated as seconds
    if current_num:
        total += int(current_num)
        found_any = True
    return total if found_any else None
''',
        "signature": "parse_duration(s: str) -> int | None",
        "docstring": "Parse a human duration string into total seconds. Supports '2h30m', '1d12h', '45s', etc. Returns None if invalid.",
        "source_project": "humanize",
        "category": "parsing",
    },
    {
        "id": "parse_csv_line",
        "function_name": "parse_csv_line",
        "source_code": '''def parse_csv_line(line: str, delimiter: str = ",", quote_char: str = '"') -> list[str]:
    """Parse a single CSV line into a list of fields.

    Handles quoted fields (including embedded delimiters, newlines, and escaped
    quotes via doubling). Strips leading/trailing whitespace from unquoted fields.
    """
    fields = []
    current = []
    in_quotes = False
    i = 0
    while i < len(line):
        c = line[i]
        if in_quotes:
            if c == quote_char:
                # Check for escaped quote (doubled)
                if i + 1 < len(line) and line[i + 1] == quote_char:
                    current.append(quote_char)
                    i += 2
                    continue
                else:
                    in_quotes = False
            else:
                current.append(c)
        else:
            if c == quote_char:
                in_quotes = True
            elif c == delimiter:
                fields.append("".join(current).strip() if not any(ch == quote_char for ch in line[:i] if False) else "".join(current))
                current = []
            else:
                current.append(c)
        i += 1
    # Append last field
    field = "".join(current)
    if not in_quotes:
        field = field.strip()
    fields.append(field)
    return fields
''',
        "signature": "parse_csv_line(line: str, delimiter: str = ',', quote_char: str = '\"') -> list[str]",
        "docstring": "Parse a single CSV line into a list of fields. Handles quoted fields including embedded delimiters and escaped quotes via doubling.",
        "source_project": "stdlib-inspired",
        "category": "parsing",
    },
    {
        "id": "parse_query_string",
        "function_name": "parse_query_string",
        "source_code": '''def parse_query_string(qs: str) -> dict[str, list[str]]:
    """Parse a URL query string into a dict of lists.

    Handles: multiple values for the same key, '+' as space, percent-encoded
    characters (%XX), missing values (key with no '=' gets empty string),
    empty keys are skipped, leading '?' is stripped.
    """
    if not isinstance(qs, str):
        return {}
    qs = qs.lstrip("?")
    if not qs:
        return {}
    result: dict[str, list[str]] = {}
    def _decode(s: str) -> str:
        s = s.replace("+", " ")
        parts = s.split("%")
        decoded = [parts[0]]
        for part in parts[1:]:
            if len(part) >= 2:
                try:
                    decoded.append(chr(int(part[:2], 16)) + part[2:])
                except ValueError:
                    decoded.append("%" + part)
            else:
                decoded.append("%" + part)
        return "".join(decoded)

    for pair in qs.split("&"):
        if not pair:
            continue
        if "=" in pair:
            key, value = pair.split("=", 1)
        else:
            key, value = pair, ""
        key = _decode(key)
        if not key:
            continue
        value = _decode(value)
        result.setdefault(key, []).append(value)
    return result
''',
        "signature": "parse_query_string(qs: str) -> dict[str, list[str]]",
        "docstring": "Parse a URL query string into a dict of lists. Handles multiple values, '+' as space, percent-encoding, missing values.",
        "source_project": "stdlib-inspired",
        "category": "parsing",
    },
    {
        "id": "parse_key_value_pairs",
        "function_name": "parse_key_value_pairs",
        "source_code": '''def parse_key_value_pairs(text: str, item_sep: str = "\\n", kv_sep: str = "=",
                          comment_char: str = "#", strip: bool = True) -> dict[str, str]:
    """Parse a simple key-value configuration text.

    Skips blank lines and comment lines. If strip=True, keys and values are
    whitespace-stripped. Duplicate keys: last value wins. Lines without the
    kv_sep are skipped.
    """
    result = {}
    for line in text.split(item_sep):
        if strip:
            line = line.strip()
        if not line:
            continue
        if comment_char and line.startswith(comment_char):
            continue
        if kv_sep not in line:
            continue
        key, value = line.split(kv_sep, 1)
        if strip:
            key = key.strip()
            value = value.strip()
        if not key:
            continue
        result[key] = value
    return result
''',
        "signature": "parse_key_value_pairs(text: str, item_sep: str = '\\n', kv_sep: str = '=', comment_char: str = '#', strip: bool = True) -> dict[str, str]",
        "docstring": "Parse a simple key-value configuration text. Skips blank lines and comments. Duplicate keys: last value wins.",
        "source_project": "boltons",
        "category": "parsing",
    },
    {
        "id": "tokenize_expression",
        "function_name": "tokenize_expression",
        "source_code": '''def tokenize_expression(expr: str) -> list[str]:
    """Tokenize a simple arithmetic expression into a list of tokens.

    Supports: integers, floats, operators (+, -, *, /, **, %), parentheses,
    and unary minus. Whitespace is ignored. Returns empty list for empty input.
    Raises ValueError for unrecognized characters.
    """
    tokens = []
    i = 0
    while i < len(expr):
        c = expr[i]
        if c in " \\t":
            i += 1
            continue
        if c in "()+*/%":
            tokens.append(c)
            i += 1
        elif c == "-":
            # Unary minus: at start, after '(' or after an operator
            if not tokens or tokens[-1] in ("(", "+", "-", "*", "/", "%", "**"):
                # Collect number with leading minus
                num = "-"
                i += 1
                has_dot = False
                while i < len(expr) and (expr[i].isdigit() or (expr[i] == "." and not has_dot)):
                    if expr[i] == ".":
                        has_dot = True
                    num += expr[i]
                    i += 1
                if num == "-":
                    tokens.append("-")
                else:
                    tokens.append(num)
            else:
                tokens.append(c)
                i += 1
        elif c == "*" and i + 1 < len(expr) and expr[i + 1] == "*":
            tokens.append("**")
            i += 2
        elif c.isdigit() or c == ".":
            num = ""
            has_dot = False
            while i < len(expr) and (expr[i].isdigit() or (expr[i] == "." and not has_dot)):
                if expr[i] == ".":
                    has_dot = True
                num += expr[i]
                i += 1
            tokens.append(num)
        else:
            raise ValueError(f"Unrecognized character: {c!r} at position {i}")
    return tokens
''',
        "signature": "tokenize_expression(expr: str) -> list[str]",
        "docstring": "Tokenize a simple arithmetic expression into tokens. Supports integers, floats, operators, parentheses, and unary minus.",
        "source_project": "custom",
        "category": "parsing",
    },

    # -------------------------------------------------------------------------
    # STRING PROCESSING
    # -------------------------------------------------------------------------
    {
        "id": "slugify",
        "function_name": "slugify",
        "source_code": '''import re
import unicodedata

def slugify(text: str, separator: str = "-", lowercase: bool = True,
            max_length: int = 0) -> str:
    """Convert text to a URL-safe slug.

    Normalizes unicode to ASCII, removes non-alphanumeric characters,
    collapses whitespace/separators, strips leading/trailing separators.
    If max_length > 0, truncates to that length without cutting words.
    """
    if not isinstance(text, str):
        return ""
    # Normalize unicode
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    if lowercase:
        text = text.lower()
    # Replace non-alphanumeric with separator
    text = re.sub(r"[^\\w\\s-]", "", text)
    text = re.sub(r"[\\s_-]+", separator, text)
    text = text.strip(separator)
    if max_length > 0 and len(text) > max_length:
        text = text[:max_length]
        # Don't cut in the middle of a word
        if separator in text:
            text = text[:text.rfind(separator)]
        text = text.strip(separator)
    return text
''',
        "signature": "slugify(text: str, separator: str = '-', lowercase: bool = True, max_length: int = 0) -> str",
        "docstring": "Convert text to a URL-safe slug. Normalizes unicode, removes non-alphanumeric, collapses separators. Optional max_length truncates without cutting words.",
        "source_project": "python-slugify",
        "category": "string_processing",
    },
    {
        "id": "word_wrap",
        "function_name": "word_wrap",
        "source_code": '''def word_wrap(text: str, width: int = 72, indent: str = "",
             break_long_words: bool = True) -> str:
    """Wrap text to specified width, preserving existing line breaks.

    Each paragraph (separated by blank lines) is wrapped independently.
    Optionally indent all lines. If break_long_words is False, words longer
    than width are left intact on their own line.
    """
    if width < 1:
        return text
    paragraphs = text.split("\\n\\n")
    wrapped_paragraphs = []
    for para in paragraphs:
        lines = []
        current_line = indent
        for word in para.split():
            if not current_line.strip():
                # First word on line
                if len(indent + word) > width and break_long_words:
                    # Break long word
                    while len(word) > width - len(indent):
                        lines.append(indent + word[:width - len(indent)])
                        word = word[width - len(indent):]
                    current_line = indent + word
                else:
                    current_line = indent + word
            elif len(current_line) + 1 + len(word) <= width:
                current_line += " " + word
            else:
                lines.append(current_line)
                if len(indent + word) > width and break_long_words:
                    while len(word) > width - len(indent):
                        lines.append(indent + word[:width - len(indent)])
                        word = word[width - len(indent):]
                    current_line = indent + word
                else:
                    current_line = indent + word
        if current_line.strip():
            lines.append(current_line)
        wrapped_paragraphs.append("\\n".join(lines))
    return "\\n\\n".join(wrapped_paragraphs)
''',
        "signature": "word_wrap(text: str, width: int = 72, indent: str = '', break_long_words: bool = True) -> str",
        "docstring": "Wrap text to specified width, preserving existing line breaks. Each paragraph wrapped independently. Optionally indent and break long words.",
        "source_project": "boltons",
        "category": "string_processing",
    },
    {
        "id": "camel_to_snake",
        "function_name": "camel_to_snake",
        "source_code": '''def camel_to_snake(name: str) -> str:
    """Convert a CamelCase or camelCase string to snake_case.

    Handles: consecutive uppercase (e.g. 'HTMLParser' -> 'html_parser'),
    digits (e.g. 'Stage2Loader' -> 'stage2_loader'), leading underscores
    preserved, already-snake_case strings returned unchanged.
    """
    if not name:
        return ""
    result = []
    # Preserve leading underscores
    i = 0
    while i < len(name) and name[i] == "_":
        result.append("_")
        i += 1
    prev_was_upper = False
    prev_was_underscore = True  # treat start as after underscore
    for j in range(i, len(name)):
        c = name[j]
        if c == "_":
            result.append("_")
            prev_was_upper = False
            prev_was_underscore = True
        elif c.isupper():
            if not prev_was_underscore:
                if not prev_was_upper:
                    result.append("_")
                elif j + 1 < len(name) and name[j + 1].islower():
                    result.append("_")
            result.append(c.lower())
            prev_was_upper = True
            prev_was_underscore = False
        elif c.isdigit():
            if not prev_was_underscore and j > i and not name[j - 1].isdigit():
                result.append("_")
            result.append(c)
            prev_was_upper = False
            prev_was_underscore = False
        else:
            result.append(c)
            prev_was_upper = False
            prev_was_underscore = False
    return "".join(result)
''',
        "signature": "camel_to_snake(name: str) -> str",
        "docstring": "Convert CamelCase or camelCase to snake_case. Handles consecutive uppercase, digits, leading underscores.",
        "source_project": "boltons",
        "category": "string_processing",
    },
    {
        "id": "truncate_text",
        "function_name": "truncate_text",
        "source_code": '''def truncate_text(text: str, max_length: int, suffix: str = "...",
                  break_words: bool = False) -> str:
    """Truncate text to max_length characters including suffix.

    If break_words is False (default), truncates at the last space before
    the limit. If the first word is longer than max_length, it is cut
    regardless. Returns text unchanged if it fits within max_length.
    """
    if not isinstance(text, str):
        return ""
    if len(text) <= max_length:
        return text
    if max_length <= len(suffix):
        return suffix[:max_length]
    truncated_length = max_length - len(suffix)
    if break_words or truncated_length <= 0:
        return text[:truncated_length] + suffix
    # Find last space within the allowed length
    truncated = text[:truncated_length]
    last_space = truncated.rfind(" ")
    if last_space <= 0:
        # No space found or only at start; break the word
        return text[:truncated_length] + suffix
    return text[:last_space] + suffix
''',
        "signature": "truncate_text(text: str, max_length: int, suffix: str = '...', break_words: bool = False) -> str",
        "docstring": "Truncate text to max_length including suffix. By default breaks at word boundary. Returns unchanged if fits.",
        "source_project": "boltons",
        "category": "string_processing",
    },
    {
        "id": "mask_sensitive_data",
        "function_name": "mask_sensitive_data",
        "source_code": '''import re

def mask_sensitive_data(text: str, mask_char: str = "*") -> str:
    """Mask emails and phone numbers in text.

    Emails: show first char and domain, mask the rest (j***@example.com).
    Phone numbers: mask all but last 4 digits. Handles formats like
    (555) 123-4567, 555-123-4567, +1-555-123-4567, 5551234567.
    """
    if not isinstance(text, str):
        return ""
    # Mask emails
    def _mask_email(match):
        email = match.group(0)
        local, domain = email.split("@")
        if len(local) <= 1:
            masked_local = local
        else:
            masked_local = local[0] + mask_char * (len(local) - 1)
        return masked_local + "@" + domain

    text = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}", _mask_email, text)

    # Mask phone numbers
    def _mask_phone(match):
        phone = match.group(0)
        digits = re.sub(r"\\D", "", phone)
        if len(digits) < 4:
            return mask_char * len(phone)
        last_four = digits[-4:]
        # Replace all digits except last 4 with mask
        result = []
        digit_count = len(digits)
        digits_seen = 0
        for c in phone:
            if c.isdigit():
                if digits_seen < digit_count - 4:
                    result.append(mask_char)
                else:
                    result.append(c)
                digits_seen += 1
            else:
                result.append(c)
        return "".join(result)

    text = re.sub(r"(?:\\+?\\d{1,3}[-.\\s]?)?(?:\\(?\\d{3}\\)?[-.\\s]?)?\\d{3}[-.\\s]?\\d{4}", _mask_phone, text)
    return text
''',
        "signature": "mask_sensitive_data(text: str, mask_char: str = '*') -> str",
        "docstring": "Mask emails and phone numbers in text. Emails: show first char and domain. Phone: mask all but last 4 digits.",
        "source_project": "custom",
        "category": "string_processing",
    },

    # -------------------------------------------------------------------------
    # DATA TRANSFORMATION
    # -------------------------------------------------------------------------
    {
        "id": "flatten_dict",
        "function_name": "flatten_dict",
        "source_code": '''def flatten_dict(d: dict, parent_key: str = "", sep: str = ".",
                 max_depth: int = 0, flatten_lists: bool = False) -> dict:
    """Flatten a nested dictionary using separator-joined keys.

    Example: {'a': {'b': 1, 'c': {'d': 2}}} -> {'a.b': 1, 'a.c.d': 2}

    max_depth: if > 0, stop flattening at this nesting level (0 = unlimited).
    flatten_lists: if True, flatten lists too using numeric indices
        e.g. {'a': [1, 2]} -> {'a.0': 1, 'a.1': 2}
    Non-dict/non-list values at any level are preserved.
    """
    items = {}
    if not isinstance(d, dict):
        return {}

    current_depth = parent_key.count(sep) + 1 if parent_key else 0

    for key, value in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(value, dict):
            if not value:
                items[new_key] = {}
            elif max_depth > 0 and current_depth >= max_depth:
                items[new_key] = value
            else:
                items.update(flatten_dict(value, new_key, sep, max_depth, flatten_lists))
        elif isinstance(value, list) and flatten_lists:
            if not value:
                items[new_key] = []
            elif max_depth > 0 and current_depth >= max_depth:
                items[new_key] = value
            else:
                for i, item in enumerate(value):
                    list_key = f"{new_key}{sep}{i}"
                    if isinstance(item, dict):
                        items.update(flatten_dict(item, list_key, sep, max_depth, flatten_lists))
                    else:
                        items[list_key] = item
        else:
            items[new_key] = value
    return items
''',
        "signature": "flatten_dict(d: dict, parent_key: str = '', sep: str = '.', max_depth: int = 0, flatten_lists: bool = False) -> dict",
        "docstring": "Flatten a nested dictionary using separator-joined keys. Optional max_depth limit and list flattening. Empty dicts/lists preserved.",
        "source_project": "boltons",
        "category": "data_transformation",
    },
    {
        "id": "deep_merge",
        "function_name": "deep_merge",
        "source_code": '''def deep_merge(base: dict, override: dict, merge_lists: bool = False) -> dict:
    """Deep merge two dictionaries.

    Values in `override` take precedence. If both values are dicts, they are
    merged recursively. If merge_lists is True and both values are lists,
    they are concatenated. Otherwise override value wins entirely.
    Returns a new dict (does not mutate inputs).
    """
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override if isinstance(override, dict) else base
    result = dict(base)
    for key, override_val in override.items():
        if key in result:
            base_val = result[key]
            if isinstance(base_val, dict) and isinstance(override_val, dict):
                result[key] = deep_merge(base_val, override_val, merge_lists)
            elif merge_lists and isinstance(base_val, list) and isinstance(override_val, list):
                result[key] = base_val + override_val
            else:
                result[key] = override_val
        else:
            result[key] = override_val
    return result
''',
        "signature": "deep_merge(base: dict, override: dict, merge_lists: bool = False) -> dict",
        "docstring": "Deep merge two dicts. Override takes precedence. Nested dicts merged recursively. Optionally concatenate lists. Returns new dict.",
        "source_project": "boltons",
        "category": "data_transformation",
    },
    {
        "id": "merge_intervals",
        "function_name": "merge_intervals",
        "source_code": '''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent intervals.

    Takes a list of (start, end) tuples and returns a sorted list of merged
    intervals. Adjacent intervals (e.g. (1,3) and (3,5)) are merged.
    Empty input returns empty list. Single-point intervals (start == end)
    are valid.
    """
    if not intervals:
        return []
    # Sort by start, then by end descending for ties
    sorted_intervals = sorted(intervals, key=lambda x: (x[0], -x[1]))
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            # Overlapping or adjacent -- extend
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
''',
        "signature": "merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]",
        "docstring": "Merge overlapping or adjacent intervals. Returns sorted merged list. Adjacent intervals are merged.",
        "source_project": "more-itertools",
        "category": "data_transformation",
    },
    {
        "id": "group_by_key",
        "function_name": "group_by_key",
        "source_code": '''def group_by_key(items: list[dict], key: str, default: str = "__none__") -> dict[str, list[dict]]:
    """Group a list of dicts by a shared key.

    Items missing the key are grouped under `default`. Preserves insertion
    order within each group. Returns empty dict for empty input.
    Raises TypeError if items is not a list or elements are not dicts.
    """
    if not isinstance(items, list):
        raise TypeError("items must be a list")
    groups: dict[str, list[dict]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise TypeError(f"Expected dict, got {type(item).__name__}")
        group_key = item.get(key, default)
        # Convert non-string keys to string for consistency
        if not isinstance(group_key, str):
            group_key = str(group_key)
        groups.setdefault(group_key, []).append(item)
    return groups
''',
        "signature": "group_by_key(items: list[dict], key: str, default: str = '__none__') -> dict[str, list[dict]]",
        "docstring": "Group a list of dicts by a shared key. Missing keys grouped under default. Preserves order.",
        "source_project": "boltons",
        "category": "data_transformation",
    },
    {
        "id": "chunk_list",
        "function_name": "chunk_list",
        "source_code": '''def chunk_list(lst: list, size: int, fill_value=None, strict: bool = False) -> list[list]:
    """Split a list into chunks of the given size.

    If strict is True, raises ValueError if the last chunk is smaller
    than size. If fill_value is not None and strict is False, the last
    chunk is padded with fill_value to reach the desired size.
    Returns empty list for empty input. Raises ValueError if size < 1.
    """
    if size < 1:
        raise ValueError("Chunk size must be at least 1")
    if not lst:
        return []
    chunks = []
    for i in range(0, len(lst), size):
        chunk = lst[i:i + size]
        chunks.append(chunk)
    if chunks and len(chunks[-1]) < size:
        if strict:
            raise ValueError(f"Last chunk has {len(chunks[-1])} items, expected {size}")
        elif fill_value is not None:
            last = chunks[-1]
            chunks[-1] = last + [fill_value] * (size - len(last))
    return chunks
''',
        "signature": "chunk_list(lst: list, size: int, fill_value=None, strict: bool = False) -> list[list]",
        "docstring": "Split a list into chunks of given size. Optional strict mode or fill padding for last chunk.",
        "source_project": "more-itertools",
        "category": "data_transformation",
    },
    {
        "id": "deduplicate_preserve_order",
        "function_name": "deduplicate_preserve_order",
        "source_code": '''def deduplicate_preserve_order(items, key=None, max_count: int = 1):
    """Remove duplicates from an iterable while preserving insertion order.

    If key is provided, it should be a callable used to extract a comparison
    key from each element. max_count controls how many times a duplicate is
    allowed (default 1 = unique only, 2 = allow one duplicate, etc.).
    Elements with unhashable keys fall back to identity comparison.
    Returns empty list for empty input. Raises ValueError if max_count < 1.
    """
    if max_count < 1:
        raise ValueError("max_count must be at least 1")
    seen_counts: dict = {}
    seen_unhashable: list = []
    unhashable_counts: list = []
    result = []
    for item in items:
        k = key(item) if key is not None else item
        try:
            hash(k)
            count = seen_counts.get(k, 0)
            if count < max_count:
                seen_counts[k] = count + 1
                result.append(item)
        except TypeError:
            # Unhashable -- fall back to linear search
            found = False
            for i, uk in enumerate(seen_unhashable):
                if uk == k:
                    if unhashable_counts[i] < max_count:
                        unhashable_counts[i] += 1
                        result.append(item)
                    found = True
                    break
            if not found:
                seen_unhashable.append(k)
                unhashable_counts.append(1)
                result.append(item)
    return result
''',
        "signature": "deduplicate_preserve_order(items, key=None, max_count: int = 1) -> list",
        "docstring": "Remove duplicates from an iterable preserving order. Optional key function and max_count for allowed repetitions. Handles unhashable elements.",
        "source_project": "boltons",
        "category": "data_transformation",
    },

    # -------------------------------------------------------------------------
    # CALCULATORS / MATH
    # -------------------------------------------------------------------------
    {
        "id": "progressive_tax",
        "function_name": "progressive_tax",
        "source_code": '''def progressive_tax(income: float, brackets: list[tuple[float, float]]) -> float:
    """Calculate tax using progressive brackets.

    brackets is a list of (threshold, rate) tuples sorted by threshold ascending.
    Each rate applies to income above the previous threshold and up to the current one.
    Income below the first threshold is untaxed. Returns 0.0 for non-positive income.

    Example: brackets = [(10000, 0.10), (40000, 0.20), (80000, 0.30)]
    means: 0-10k: 10%, 10k-40k: 20%, 40k-80k: 30%, 80k+: 30% (last rate continues)
    """
    if income <= 0 or not brackets:
        return 0.0
    tax = 0.0
    prev_threshold = 0.0
    for threshold, rate in brackets:
        if income <= prev_threshold:
            break
        taxable = min(income, threshold) - prev_threshold
        if taxable > 0:
            tax += taxable * rate
        prev_threshold = threshold
    # Income above the last bracket
    if income > prev_threshold:
        tax += (income - prev_threshold) * brackets[-1][1]
    return round(tax, 2)
''',
        "signature": "progressive_tax(income: float, brackets: list[tuple[float, float]]) -> float",
        "docstring": "Calculate tax using progressive brackets. Each rate applies to income in that bracket's range. Returns 0.0 for non-positive income.",
        "source_project": "custom",
        "category": "calculators",
    },
    {
        "id": "compound_interest",
        "function_name": "compound_interest",
        "source_code": '''def compound_interest(principal: float, annual_rate: float, years: int,
                      compounding: int = 12, monthly_contribution: float = 0.0) -> dict:
    """Calculate compound interest with optional monthly contributions.

    Args:
        principal: Starting amount (must be >= 0)
        annual_rate: Annual interest rate as decimal (e.g. 0.05 for 5%)
        years: Number of years (must be >= 0)
        compounding: Times interest compounds per year (default 12)
        monthly_contribution: Additional amount added each month

    Returns dict with: final_amount, total_contributions, total_interest
    Raises ValueError for invalid inputs.
    """
    if principal < 0 or years < 0 or compounding < 1:
        raise ValueError("Invalid input: principal and years must be non-negative, compounding >= 1")
    if years == 0:
        return {"final_amount": round(principal, 2), "total_contributions": 0.0, "total_interest": 0.0}
    rate_per_period = annual_rate / compounding
    total_periods = compounding * years
    # Future value of principal
    fv_principal = principal * (1 + rate_per_period) ** total_periods
    # Future value of contributions (annuity)
    total_contributions = monthly_contribution * 12 * years
    if monthly_contribution > 0 and rate_per_period > 0:
        contribution_per_period = monthly_contribution * 12 / compounding
        fv_contributions = contribution_per_period * (((1 + rate_per_period) ** total_periods - 1) / rate_per_period)
    elif monthly_contribution > 0:
        fv_contributions = monthly_contribution * 12 * years
    else:
        fv_contributions = 0.0
    final_amount = fv_principal + fv_contributions
    total_interest = final_amount - principal - total_contributions
    return {
        "final_amount": round(final_amount, 2),
        "total_contributions": round(total_contributions, 2),
        "total_interest": round(total_interest, 2),
    }
''',
        "signature": "compound_interest(principal: float, annual_rate: float, years: int, compounding: int = 12, monthly_contribution: float = 0.0) -> dict",
        "docstring": "Calculate compound interest with optional monthly contributions. Returns dict with final_amount, total_contributions, total_interest.",
        "source_project": "custom",
        "category": "calculators",
    },
    {
        "id": "roman_to_int",
        "function_name": "roman_to_int",
        "source_code": '''def roman_to_int(s: str) -> int | None:
    """Convert a Roman numeral string to an integer.

    Handles standard subtractive notation (IV=4, IX=9, XL=40, XC=90,
    CD=400, CM=900). Returns None for empty strings or strings with
    invalid characters. Case-insensitive.
    """
    if not isinstance(s, str) or not s:
        return None
    s = s.upper().strip()
    if not s:
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    for c in s:
        if c not in values:
            return None
    result = 0
    prev = 0
    for c in reversed(s):
        curr = values[c]
        if curr < prev:
            result -= curr
        else:
            result += curr
        prev = curr
    return result if result > 0 else None
''',
        "signature": "roman_to_int(s: str) -> int | None",
        "docstring": "Convert a Roman numeral string to an integer. Handles subtractive notation. Returns None for invalid input. Case-insensitive.",
        "source_project": "custom",
        "category": "calculators",
    },

    # -------------------------------------------------------------------------
    # FORMATTING
    # -------------------------------------------------------------------------
    {
        "id": "format_bytes",
        "function_name": "format_bytes",
        "source_code": '''def format_bytes(num_bytes: int | float, binary: bool = True,
                 precision: int = 1) -> str:
    """Format a byte count into a human-readable string.

    If binary=True, uses powers of 1024 (KiB, MiB, GiB, etc.).
    If binary=False, uses powers of 1000 (KB, MB, GB, etc.).
    Negative values are formatted with a leading minus sign.
    Returns '0 B' for zero.
    """
    if num_bytes == 0:
        return "0 B"
    negative = num_bytes < 0
    num_bytes = abs(num_bytes)
    if binary:
        base = 1024
        suffixes = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"]
    else:
        base = 1000
        suffixes = ["B", "KB", "MB", "GB", "TB", "PB", "EB"]
    for i, suffix in enumerate(suffixes):
        unit = base ** i
        if num_bytes < base ** (i + 1) or i == len(suffixes) - 1:
            value = num_bytes / unit
            if value == int(value):
                formatted = f"{int(value)} {suffix}"
            else:
                formatted = f"{value:.{precision}f} {suffix}"
            return f"-{formatted}" if negative else formatted
    return f"{num_bytes} B"
''',
        "signature": "format_bytes(num_bytes: int | float, binary: bool = True, precision: int = 1) -> str",
        "docstring": "Format a byte count into human-readable string. Supports binary (KiB) and decimal (KB) units. Handles negatives.",
        "source_project": "humanize",
        "category": "formatting",
    },
    {
        "id": "format_relative_time",
        "function_name": "format_relative_time",
        "source_code": '''def format_relative_time(seconds: int | float) -> str:
    """Format a number of seconds into a human-readable relative time string.

    Positive values are in the past ('3 minutes ago'), negative values
    are in the future ('in 2 hours'). Uses the largest appropriate unit.
    Thresholds: <60s -> seconds, <3600s -> minutes, <86400s -> hours,
    <604800s -> days, <2592000s -> weeks, <31536000s -> months, else years.
    """
    if not isinstance(seconds, (int, float)):
        return "just now"
    future = seconds < 0
    seconds = abs(seconds)
    if seconds < 10:
        return "just now"
    thresholds = [
        (60, "second"),
        (3600, "minute"),
        (86400, "hour"),
        (604800, "day"),
        (2592000, "week"),
        (31536000, "month"),
        (float("inf"), "year"),
    ]
    prev_limit = 0
    for limit, unit in thresholds:
        if seconds < limit:
            if unit == "second":
                count = int(seconds)
            elif unit == "minute":
                count = int(seconds / 60)
            elif unit == "hour":
                count = int(seconds / 3600)
            elif unit == "day":
                count = int(seconds / 86400)
            elif unit == "week":
                count = int(seconds / 604800)
            elif unit == "month":
                count = int(seconds / 2592000)
            else:
                count = int(seconds / 31536000)
            count = max(1, count)
            plural = "s" if count != 1 else ""
            label = f"{count} {unit}{plural}"
            return f"in {label}" if future else f"{label} ago"
        prev_limit = limit
    return "a long time ago"
''',
        "signature": "format_relative_time(seconds: int | float) -> str",
        "docstring": "Format seconds into relative time string. Positive='ago', negative='in'. Uses largest appropriate unit.",
        "source_project": "humanize",
        "category": "formatting",
    },
    {
        "id": "format_number",
        "function_name": "format_number",
        "source_code": '''def format_number(value: int | float, thousands_sep: str = ",",
                  decimal_sep: str = ".", precision: int | None = None,
                  prefix: str = "", suffix: str = "") -> str:
    """Format a number with thousands separator and optional prefix/suffix.

    Examples: format_number(1234567.89) -> '1,234,567.89'
              format_number(0.5, prefix='$', precision=2) -> '$0.50'
              format_number(-1000) -> '-1,000'
    """
    if not isinstance(value, (int, float)):
        return str(value)
    negative = value < 0
    value = abs(value)
    if precision is not None:
        value = round(value, precision)
    if isinstance(value, float) or precision is not None:
        if precision is not None:
            str_val = f"{value:.{precision}f}"
        else:
            str_val = str(value)
        if "." in str_val:
            int_part, dec_part = str_val.split(".")
        else:
            int_part, dec_part = str_val, ""
    else:
        int_part = str(int(value))
        dec_part = ""
    # Add thousands separator
    digits = list(int_part)
    groups = []
    while digits:
        group = digits[-3:]
        groups.insert(0, "".join(group))
        digits = digits[:-3]
    formatted = thousands_sep.join(groups)
    if dec_part:
        formatted += decimal_sep + dec_part
    if negative:
        formatted = "-" + formatted
    return prefix + formatted + suffix
''',
        "signature": "format_number(value, thousands_sep=',', decimal_sep='.', precision=None, prefix='', suffix='') -> str",
        "docstring": "Format a number with thousands separator and optional prefix/suffix. Handles negatives and decimal precision.",
        "source_project": "humanize",
        "category": "formatting",
    },

    # -------------------------------------------------------------------------
    # COLLECTIONS / ALGORITHMS
    # -------------------------------------------------------------------------
    {
        "id": "topological_sort",
        "function_name": "topological_sort",
        "source_code": '''def topological_sort(graph: dict[str, list[str]]) -> list[str] | None:
    """Topological sort of a directed acyclic graph (Kahn's algorithm).

    graph: dict mapping node -> list of nodes it depends on (predecessors).
    Returns a list of nodes in valid topological order, or None if the graph
    has a cycle. Nodes with no dependencies come first.
    """
    if not isinstance(graph, dict):
        return None
    # Collect all nodes (including those only appearing as dependencies)
    all_nodes = set(graph.keys())
    for deps in graph.values():
        all_nodes.update(deps)
    # Build in-degree map
    in_degree = {node: 0 for node in all_nodes}
    # Build adjacency list (reverse: dependency -> dependent)
    successors: dict[str, list[str]] = {node: [] for node in all_nodes}
    for node, deps in graph.items():
        for dep in deps:
            successors[dep].append(node)
            in_degree[node] = in_degree.get(node, 0) + 1
    # Start with nodes that have no dependencies
    queue = sorted([n for n in all_nodes if in_degree[n] == 0])
    result = []
    while queue:
        node = queue.pop(0)
        result.append(node)
        for successor in sorted(successors.get(node, [])):
            in_degree[successor] -= 1
            if in_degree[successor] == 0:
                queue.append(successor)
        queue.sort()
    if len(result) != len(all_nodes):
        return None  # Cycle detected
    return result
''',
        "signature": "topological_sort(graph: dict[str, list[str]]) -> list[str] | None",
        "docstring": "Topological sort using Kahn's algorithm. Returns ordered list or None if cycle detected. Nodes with no deps come first.",
        "source_project": "boltons",
        "category": "collections",
    },
    {
        "id": "sliding_window",
        "function_name": "sliding_window",
        "source_code": '''def sliding_window(iterable, size: int, step: int = 1, fill_value=None,
                   partial: bool = False) -> list[tuple]:
    """Generate sliding windows over an iterable.

    Args:
        iterable: Input sequence
        size: Window size (must be >= 1)
        step: Step between windows (must be >= 1)
        fill_value: Value to fill partial windows (only when partial=True)
        partial: If True, include partial windows at the end

    Returns list of tuples, each of length `size`.
    """
    if size < 1 or step < 1:
        raise ValueError("size and step must be >= 1")
    items = list(iterable)
    if not items:
        return []
    windows = []
    i = 0
    while i <= len(items) - size:
        windows.append(tuple(items[i:i + size]))
        i += step
    # Handle partial window at the end
    if partial and i < len(items):
        remaining = tuple(items[i:])
        if fill_value is not None:
            remaining = remaining + (fill_value,) * (size - len(remaining))
        windows.append(remaining)
    return windows
''',
        "signature": "sliding_window(iterable, size: int, step: int = 1, fill_value=None, partial: bool = False) -> list[tuple]",
        "docstring": "Generate sliding windows over an iterable. Configurable size, step, and partial window handling.",
        "source_project": "more-itertools",
        "category": "collections",
    },
    {
        "id": "set_reconcile",
        "function_name": "set_reconcile",
        "source_code": '''def set_reconcile(old: list, new: list, key=None, detect_modified: bool = False) -> dict:
    """Compare two lists and return added, removed, unchanged, and optionally modified items.

    If key is provided, it's used to identify items (e.g. key=lambda x: x['id']).
    Without key, items are compared directly.

    If detect_modified=True, items present in both lists (by key) but not equal
    are reported as 'modified' instead of 'unchanged'. Each modified entry is a
    tuple of (old_item, new_item).

    Returns: {"added": [...], "removed": [...], "unchanged": [...], "modified": [...]}
    Preserves order. Raises TypeError if old or new is not a list.
    """
    if not isinstance(old, list) or not isinstance(new, list):
        raise TypeError("old and new must be lists")

    if key is None:
        key = lambda x: x

    old_by_key = {}
    for item in old:
        k = key(item)
        old_by_key[k] = item

    new_by_key = {}
    for item in new:
        k = key(item)
        new_by_key[k] = item

    added = []
    for item in new:
        k = key(item)
        if k not in old_by_key:
            added.append(item)

    removed = []
    for item in old:
        k = key(item)
        if k not in new_by_key:
            removed.append(item)

    unchanged = []
    modified = []
    for item in old:
        k = key(item)
        if k in new_by_key:
            if detect_modified and item != new_by_key[k]:
                modified.append((item, new_by_key[k]))
            else:
                unchanged.append(item)

    result = {"added": added, "removed": removed, "unchanged": unchanged}
    if detect_modified:
        result["modified"] = modified
    return result
''',
        "signature": "set_reconcile(old: list, new: list, key=None, detect_modified: bool = False) -> dict",
        "docstring": "Compare two lists. Returns added, removed, unchanged items. Optionally detects modified items. Key function for identity.",
        "source_project": "boltons",
        "category": "collections",
    },
    {
        "id": "lru_cache_dict",
        "function_name": "LRUCache",
        "source_code": '''from collections import OrderedDict

class LRUCache:
    """A simple LRU (Least Recently Used) cache with a fixed max size.

    Supports get(key) and put(key, value). When capacity is exceeded,
    the least recently used item is evicted. Both get and put count as
    'use' for LRU ordering.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Capacity must be at least 1")
        self.capacity = capacity
        self._cache: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        """Get value by key. Returns default if not found. Marks key as recently used."""
        if key not in self._cache:
            return default
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key, value):
        """Insert or update a key-value pair. Evicts LRU item if at capacity."""
        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key] = value
        else:
            if len(self._cache) >= self.capacity:
                self._cache.popitem(last=False)
            self._cache[key] = value

    def __len__(self):
        return len(self._cache)

    def __contains__(self, key):
        return key in self._cache

    def keys(self):
        return list(self._cache.keys())
''',
        "signature": "LRUCache(capacity: int)",
        "docstring": "A simple LRU cache with fixed max size. Supports get(key) and put(key, value). Evicts least recently used item when full.",
        "source_project": "boltons",
        "category": "collections",
    },

    # -------------------------------------------------------------------------
    # RETRY / BACKOFF
    # -------------------------------------------------------------------------
    {
        "id": "retry_with_backoff",
        "function_name": "retry_with_backoff",
        "source_code": '''import time

def retry_with_backoff(fn, max_retries: int = 3, base_delay: float = 1.0,
                       max_delay: float = 60.0, backoff_factor: float = 2.0,
                       exceptions: tuple = (Exception,),
                       _sleep=time.sleep) -> any:
    """Call fn() with exponential backoff retry on failure.

    Retries up to max_retries times. Delay starts at base_delay and
    multiplies by backoff_factor each retry, capped at max_delay.
    Only retries on exceptions listed in `exceptions` tuple.
    Raises the last exception if all retries are exhausted.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    last_exception = None
    delay = base_delay
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except exceptions as e:
            last_exception = e
            if attempt < max_retries:
                _sleep(min(delay, max_delay))
                delay *= backoff_factor
            else:
                raise
    raise last_exception  # Should not reach here
''',
        "signature": "retry_with_backoff(fn, max_retries=3, base_delay=1.0, max_delay=60.0, backoff_factor=2.0, exceptions=(Exception,), _sleep=time.sleep)",
        "docstring": "Call fn() with exponential backoff retry on failure. Configurable retries, delays, and exception types.",
        "source_project": "boltons",
        "category": "utilities",
    },

    # -------------------------------------------------------------------------
    # JSON / SERIALIZATION
    # -------------------------------------------------------------------------
    {
        "id": "json_path_extract",
        "function_name": "json_path_extract",
        "source_code": '''def json_path_extract(data, path: str, default=None):
    """Extract a value from nested data using a dot-notation path.

    Supports: dot notation ('a.b.c'), array indexing ('items[0]'),
    nested arrays ('a[0].b[1]'). Returns default if any part of
    the path doesn't exist.
    """
    if not isinstance(path, str) or not path:
        return default
    import re
    parts = re.split(r"\\.", path)
    current = data
    for part in parts:
        if current is None:
            return default
        # Check for array index
        match = re.match(r"^(\\w+)\\[(\\d+)\\]$", part)
        if match:
            key, index = match.group(1), int(match.group(2))
            if isinstance(current, dict):
                current = current.get(key, default)
            else:
                return default
            if isinstance(current, (list, tuple)):
                if index < len(current):
                    current = current[index]
                else:
                    return default
            else:
                return default
        elif part.isdigit():
            # Bare numeric index
            if isinstance(current, (list, tuple)):
                idx = int(part)
                if idx < len(current):
                    current = current[idx]
                else:
                    return default
            elif isinstance(current, dict):
                current = current.get(part, current.get(int(part), default))
            else:
                return default
        else:
            if isinstance(current, dict):
                current = current.get(part, default)
            else:
                return default
    return current
''',
        "signature": "json_path_extract(data, path: str, default=None)",
        "docstring": "Extract a value from nested data using dot-notation path. Supports 'a.b.c', 'items[0]', 'a[0].b[1]'. Returns default if not found.",
        "source_project": "boltons",
        "category": "data_transformation",
    },

    # -------------------------------------------------------------------------
    # DATE/TIME
    # -------------------------------------------------------------------------
    {
        "id": "is_business_day",
        "function_name": "is_business_day",
        "source_code": '''from datetime import date, timedelta

def is_business_day(d: date, holidays: list[date] | None = None) -> bool:
    """Check if a date is a business day (Mon-Fri, not a holiday).

    holidays: optional list of holiday dates to exclude.
    """
    if not isinstance(d, date):
        raise TypeError(f"Expected date, got {type(d).__name__}")
    if d.weekday() >= 5:
        return False
    if holidays and d in holidays:
        return False
    return True


def business_days_between(start: date, end: date,
                          holidays: list[date] | None = None) -> int:
    """Count business days between two dates (inclusive of start, exclusive of end).

    If end < start, returns negative count. Weekends and holidays are excluded.
    """
    if not isinstance(start, date) or not isinstance(end, date):
        raise TypeError("start and end must be date objects")
    if start == end:
        return 0
    sign = 1
    if end < start:
        start, end = end, start
        sign = -1
    count = 0
    current = start
    while current < end:
        if is_business_day(current, holidays):
            count += 1
        current += timedelta(days=1)
    return count * sign
''',
        "signature": "business_days_between(start: date, end: date, holidays: list[date] | None = None) -> int",
        "docstring": "Count business days between two dates. Inclusive of start, exclusive of end. Negative if end < start. Excludes weekends and holidays.",
        "source_project": "python-dateutil",
        "category": "date_time",
    },

    # -------------------------------------------------------------------------
    # PAGINATION
    # -------------------------------------------------------------------------
    {
        "id": "paginate",
        "function_name": "paginate",
        "source_code": '''def paginate(items: list, page: int = 1, per_page: int = 10) -> dict:
    """Paginate a list and return page info.

    Returns dict with: items (current page), page, per_page, total_items,
    total_pages, has_next, has_prev.
    Page numbers are 1-based. Out-of-range pages return empty items.
    Raises ValueError if per_page < 1 or page < 1.
    """
    if per_page < 1:
        raise ValueError("per_page must be at least 1")
    if page < 1:
        raise ValueError("page must be at least 1")
    total_items = len(items)
    total_pages = max(1, (total_items + per_page - 1) // per_page)
    start = (page - 1) * per_page
    end = start + per_page
    page_items = items[start:end] if start < total_items else []
    return {
        "items": page_items,
        "page": page,
        "per_page": per_page,
        "total_items": total_items,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_prev": page > 1,
    }
''',
        "signature": "paginate(items: list, page: int = 1, per_page: int = 10) -> dict",
        "docstring": "Paginate a list and return page info dict. 1-based pages. Includes has_next, has_prev, total_pages.",
        "source_project": "custom",
        "category": "utilities",
    },

    # -------------------------------------------------------------------------
    # CACHING / RATE LIMITING
    # -------------------------------------------------------------------------
    {
        "id": "rate_limiter",
        "function_name": "RateLimiter",
        "source_code": '''import time

class RateLimiter:
    """Token bucket rate limiter.

    Allows `rate` calls per `period` seconds. Uses token bucket algorithm:
    tokens refill continuously, each call consumes one token.
    Thread-safe is NOT guaranteed (single-threaded use only).
    """

    def __init__(self, rate: int, period: float = 1.0, _time=time.time):
        if rate < 1:
            raise ValueError("rate must be at least 1")
        if period <= 0:
            raise ValueError("period must be positive")
        self.rate = rate
        self.period = period
        self._time = _time
        self._tokens = float(rate)
        self._last_refill = _time()

    def _refill(self):
        now = self._time()
        elapsed = now - self._last_refill
        self._tokens = min(self.rate, self._tokens + elapsed * (self.rate / self.period))
        self._last_refill = now

    def allow(self) -> bool:
        """Check if a request is allowed. Consumes a token if yes."""
        self._refill()
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        return False

    def wait_time(self) -> float:
        """Return seconds to wait before next allowed request. 0 if allowed now."""
        self._refill()
        if self._tokens >= 1.0:
            return 0.0
        deficit = 1.0 - self._tokens
        return deficit * (self.period / self.rate)
''',
        "signature": "RateLimiter(rate: int, period: float = 1.0)",
        "docstring": "Token bucket rate limiter. Allows `rate` calls per `period` seconds. Methods: allow() -> bool, wait_time() -> float.",
        "source_project": "custom",
        "category": "utilities",
    },

    # -------------------------------------------------------------------------
    # DIFFING
    # -------------------------------------------------------------------------
    {
        "id": "compute_diff_stats",
        "function_name": "compute_diff_stats",
        "source_code": '''def compute_diff_stats(old: str, new: str) -> dict:
    """Compute simple diff statistics between two multi-line strings.

    Returns dict with: added_lines, removed_lines, changed_lines, unchanged_lines,
    total_old, total_new, similarity (0.0-1.0 ratio of unchanged to max lines).
    Uses line-by-line comparison (not character-level).
    """
    old_lines = old.splitlines() if old else []
    new_lines = new.splitlines() if new else []

    # Simple LCS-based diff using dynamic programming
    m, n = len(old_lines), len(new_lines)
    # Build LCS length table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if old_lines[i - 1] == new_lines[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    unchanged = dp[m][n]
    removed = m - unchanged
    added = n - unchanged
    total = max(m, n)
    similarity = unchanged / total if total > 0 else 1.0

    return {
        "added_lines": added,
        "removed_lines": removed,
        "unchanged_lines": unchanged,
        "total_old": m,
        "total_new": n,
        "similarity": round(similarity, 4),
    }
''',
        "signature": "compute_diff_stats(old: str, new: str) -> dict",
        "docstring": "Compute diff statistics between two strings. Returns added/removed/unchanged line counts and similarity ratio.",
        "source_project": "custom",
        "category": "utilities",
    },
]

# Which IDs go to train (with example tests)
TRAIN_IDS = {
    "validate_ipv4",
    "parse_duration",
    "flatten_dict",
    "slugify",
    "progressive_tax",
    "format_bytes",
    "chunk_list",
    "topological_sort",
    "paginate",
    "camel_to_snake",
}

# Example tests for train functions (agent sees these as reference)
TRAIN_EXAMPLE_TESTS = {
    "validate_ipv4": '''def test_valid_simple():
    assert validate_ipv4("192.168.1.1") == True

def test_valid_zeros():
    assert validate_ipv4("0.0.0.0") == True

def test_valid_max():
    assert validate_ipv4("255.255.255.255") == True

def test_invalid_leading_zero():
    assert validate_ipv4("01.01.01.01") == False

def test_invalid_too_many_parts():
    assert validate_ipv4("1.2.3.4.5") == False

def test_invalid_empty():
    assert validate_ipv4("") == False
''',
    "parse_duration": '''def test_hours_minutes():
    assert parse_duration("2h30m") == 9000

def test_seconds_only():
    assert parse_duration("45s") == 45

def test_bare_number():
    assert parse_duration("90") == 90

def test_with_spaces():
    assert parse_duration("1h 30m 15s") == 5415

def test_empty():
    assert parse_duration("") is None
''',
    "flatten_dict": '''def test_simple_nested():
    assert flatten_dict({"a": {"b": 1}}) == {"a.b": 1}

def test_deep_nested():
    assert flatten_dict({"a": {"b": {"c": 2}}}) == {"a.b.c": 2}

def test_flat_already():
    assert flatten_dict({"x": 1, "y": 2}) == {"x": 1, "y": 2}

def test_empty():
    assert flatten_dict({}) == {}

def test_flatten_list():
    result = flatten_dict({"a": [1, 2]}, flatten_lists=True)
    assert result == {"a.0": 1, "a.1": 2}

def test_max_depth():
    result = flatten_dict({"a": {"b": {"c": 1}}}, max_depth=1)
    assert result == {"a.b": {"c": 1}}
''',
    "slugify": '''def test_basic():
    assert slugify("Hello World") == "hello-world"

def test_special_chars():
    assert slugify("What's Up?") == "whats-up"

def test_multiple_spaces():
    assert slugify("  Too   Many   Spaces  ") == "too-many-spaces"
''',
    "progressive_tax": '''def test_single_bracket():
    assert progressive_tax(10000, [(10000, 0.10)]) == 1000.0

def test_zero_income():
    assert progressive_tax(0, [(10000, 0.10)]) == 0.0

def test_multiple_brackets():
    # 10000 * 0.10 + 30000 * 0.20 = 1000 + 6000 = 7000
    assert progressive_tax(40000, [(10000, 0.10), (40000, 0.20)]) == 7000.0
''',
    "format_bytes": '''def test_zero():
    assert format_bytes(0) == "0 B"

def test_kilobytes():
    assert format_bytes(1024) == "1 KiB"

def test_megabytes():
    assert format_bytes(1048576) == "1 MiB"

def test_decimal():
    assert format_bytes(1000, binary=False) == "1 KB"
''',
    "chunk_list": '''def test_even_split():
    assert chunk_list([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

def test_uneven_split():
    assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]

def test_empty():
    assert chunk_list([], 3) == []
''',
    "topological_sort": '''def test_simple_chain():
    result = topological_sort({"a": [], "b": ["a"], "c": ["b"]})
    assert result == ["a", "b", "c"]

def test_cycle():
    assert topological_sort({"a": ["b"], "b": ["a"]}) is None

def test_empty():
    assert topological_sort({}) == []
''',
    "paginate": '''def test_first_page():
    result = paginate(list(range(25)), page=1, per_page=10)
    assert result["items"] == list(range(10))
    assert result["has_next"] == True
    assert result["has_prev"] == False

def test_last_page():
    result = paginate(list(range(25)), page=3, per_page=10)
    assert result["items"] == [20, 21, 22, 23, 24]
    assert result["has_next"] == False
''',
    "camel_to_snake": '''def test_simple():
    assert camel_to_snake("CamelCase") == "camel_case"

def test_consecutive_upper():
    assert camel_to_snake("HTMLParser") == "html_parser"

def test_already_snake():
    assert camel_to_snake("already_snake") == "already_snake"
''',
}
