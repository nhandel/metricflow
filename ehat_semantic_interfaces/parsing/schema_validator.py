from __future__ import annotations

from jsonschema import Draft7Validator, ValidationError
from jsonschema.validators import extend

from ehat_semantic_interfaces.parsing.parse_errors import describe_unknown_field
from ehat_semantic_interfaces.parsing.yaml_loader import PARSING_CONTEXT_KEY


def _find_unknown_fields(validator, aP, instance, schema):  # type: ignore[no-untyped-def]
    """Replaces `additionalProperties`, so that the error has the field that was meant.

    The YAML loader adds `PARSING_CONTEXT_KEY` to each mapping, so that isn't an error.
    """
    if not validator.is_type(instance, "object"):
        return
    known_names = schema.get("properties", {})
    for name, value in instance.items():
        if name in known_names or name == PARSING_CONTEXT_KEY:
            continue
        if validator.is_type(aP, "object"):
            yield from validator.descend(value, aP, path=name)
        elif not aP:
            yield ValidationError(describe_unknown_field(str(name), known_names), path=(name,))


# Extend takes a given validator, and overrides/adds the specified validators for the validator
# Thus here we are overriding Draft7Validator's `additionalProperties` validator
SchemaValidator = extend(validator=Draft7Validator, validators={"additionalProperties": _find_unknown_fields})
