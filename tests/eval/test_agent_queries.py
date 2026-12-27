from src.eval.agent_queries import key, summary


def test_summary_counts_searches_and_different_queries():
    rule = {"game": 0, "tool": "check_rules", "option": "rules", "query": "Can I attack?", "results": ["R-BAT-01"]}
    card = {"game": 0, "tool": "check_card", "option": "my_card", "query": "a removal", "results": ["A", "B"]}
    cs = [rule, rule, {**rule, "game": 1}, card]
    s = summary(cs, {key(rule): {**rule, "answered": "yes"}, key(card): {**card, "relevant": ["B"]}})
    assert s["searches"] == 4 and s["repeated_in_the_same_game"] == 1
    assert s["rules_answered"] == {"yes": 1} and s["rules_questions"] == 1
    assert s["my_card"] == {"queries": 1, "first_card_relevant": 0, "one_relevant_in_3": 1,
                            "relevant_cards": 1, "cards": 2}
