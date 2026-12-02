# Local building-rule configuration

`architectural_cv/compliance.py` never asserts a regulatory limit it cannot
verify.  By default all jurisdiction-specific limits are reported as
`NEEDS INFORMATION` or `UNABLE TO VERIFY`.

To enable numeric checks, create `local_rules.json` in this folder with limits
taken from the provisions adopted for your project (National Building Code of
India 2016 plus the applicable state/municipal bye-laws and development
authority regulations).  Example shape:

```json
{
  "limits": {
    "room_area": {"value": 12.5, "unit": "m2", "clause": "NBC 2016 Part 3, Sec. 3 - cite exact adopted clause"},
    "door_width": {"value": 0.9, "unit": "m", "clause": "Adopted bye-law clause"},
    "far": {"value": 1.5, "unit": "ratio", "clause": "Development authority regulations"}
  },
  "references": {}
}
```

Each value must be verified against the current adopted text for the project's
jurisdiction before it is entered.  The UI always labels the output as a
preliminary assessment, not an official approval.
