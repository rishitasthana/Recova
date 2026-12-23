from recova.gateway.simulated import PaymentContext, SimulatedGateway


def test_simulator_seed_repeats_retry_outcomes():
    context = PaymentContext("issuer_unavailable", 49900, day_of_month=8)
    first = SimulatedGateway(22)
    second = SimulatedGateway(22)
    assert [first.retry_payment("p", context) for _ in range(20)] == [
        second.retry_payment("p", context) for _ in range(20)
    ]


def test_probability_uses_subtype_salary_day_segment_and_retry_delay():
    base = PaymentContext("insufficient_funds", 49900, day_of_month=8)
    salary = PaymentContext("insufficient_funds", 49900, day_of_month=1)
    high_value = PaymentContext("insufficient_funds", 49900, day_of_month=8,
                                customer_segment="high_value", retry_delay_days=3)
    assert SimulatedGateway.recovery_probability(salary) > SimulatedGateway.recovery_probability(base)
    assert SimulatedGateway.recovery_probability(high_value) > SimulatedGateway.recovery_probability(base)


def test_hard_declines_can_recover_after_reminder_only():
    context = PaymentContext("card_lost", 100000, hard_decline=True)
    assert SimulatedGateway.recovery_probability(context) == 0
    assert SimulatedGateway.recovery_probability(context, after_reminder=True) > 0
