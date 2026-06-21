"""
Reasoning Engine

Purpose:
Generate transparent maintenance decision support using:

- Predicted RUL
- Uncertainty
- Risk Category

Outputs:
- Decision Confidence
- Maintenance Priority
- Reasoning Trace
- Decision Rationale

The module is intentionally deterministic and
rule-based to preserve explainability and
reviewer defensibility.
"""


def get_decision_confidence(
    uncertainty,
    low_threshold,
    high_threshold
):
    """
    Determine confidence level from
    percentile-based uncertainty thresholds.

    Lower uncertainty = higher confidence.
    """

    if uncertainty <= low_threshold:
        return "HIGH"

    elif uncertainty <= high_threshold:
        return "MEDIUM"

    else:
        return "LOW"


def get_priority(
    predicted_rul,
    risk_category,
    confidence
):
    """
    Determine maintenance priority.
    """

    risk_category = str(risk_category).strip().lower()

    # Critical condition
    if (
        risk_category == "high"
        and predicted_rul < 15
        and confidence == "HIGH"
    ):
        return "CRITICAL"

    # High priority
    elif risk_category == "high":
        return "HIGH"

    # Medium priority
    elif risk_category == "medium":
        return "MEDIUM"

    # Low priority
    else:
        return "LOW"


def generate_reasoning_trace(
    predicted_rul,
    uncertainty,
    risk_category,
    priority,
    low_threshold,
    high_threshold
):
    """
    Generate detailed reasoning trace.
    """

    confidence = get_decision_confidence(
        uncertainty,
        low_threshold,
        high_threshold
    )

    reasoning_steps = []

    # RUL analysis
    if predicted_rul < 15:
        reasoning_steps.append(
            "Predicted RUL is critically low"
        )

    elif predicted_rul < 30:
        reasoning_steps.append(
            "Predicted RUL indicates approaching maintenance window"
        )

    else:
        reasoning_steps.append(
            "Predicted RUL remains within acceptable range"
        )

    # Risk analysis
    reasoning_steps.append(
        f"Risk category assessed as {risk_category}"
    )

    # Confidence analysis
    reasoning_steps.append(
        f"Prediction confidence is {confidence}"
    )

    # Final decision
    if priority == "CRITICAL":
        reasoning_steps.append(
            "Immediate maintenance intervention recommended"
        )

    elif priority == "HIGH":
        reasoning_steps.append(
            "Maintenance scheduling should be prioritized"
        )

    elif priority == "MEDIUM":
        reasoning_steps.append(
            "Preventive inspection is recommended"
        )

    else:
        reasoning_steps.append(
            "Continue routine monitoring"
        )

    return " | ".join(reasoning_steps)


def generate_decision_rationale(
    risk_category,
    confidence,
    priority
):
    """
    Generate concise human-readable rationale
    for dashboard display and reporting.
    """

    if priority == "CRITICAL":
        return (
            "Critical risk conditions with high prediction "
            "confidence indicate immediate maintenance action."
        )

    elif priority == "HIGH":
        return (
            "High-risk degradation patterns suggest that "
            "maintenance should be scheduled as soon as possible."
        )

    elif priority == "MEDIUM":

        if confidence == "HIGH":
            return (
                "Moderate risk with reliable prediction confidence "
                "supports preventive inspection planning."
            )

        elif confidence == "MEDIUM":
            return (
                "Moderate risk conditions warrant inspection and "
                "continued monitoring."
            )

        else:
            return (
                "Moderate risk is detected, but prediction uncertainty "
                "suggests cautious monitoring before intervention."
            )

    else:

        if confidence == "LOW":
            return (
                "Low risk is observed, although prediction uncertainty "
                "suggests continued observation."
            )

        return (
            "System health appears stable and routine monitoring "
            "is sufficient."
        )


def get_maintenance_action(priority):
    """
    Generate specific maintenance action recommendation based on priority level.
    """
    priority = str(priority).upper().strip()
    if priority == "CRITICAL":
        return "Immediate maintenance required. Ground aircraft engine."
    elif priority == "HIGH":
        return "Schedule maintenance within next 10 cycles & reserve spare parts"
    elif priority == "MEDIUM":
        return "Schedule inspection & physical check in next 25 cycles"
    else:
        return "Continue operation & routine telemetry logging"