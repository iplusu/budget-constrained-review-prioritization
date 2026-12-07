# A4 Y/N sensitivity — YN-1..YN-4

- yelpchi_hotel_ynctx C1_C2_graph_vs_B6: v1.3 {'favors_comparator': 10, 'uncertain': 6} -> Y/N {'favors_comparator': 1, 'uncertain': 5, 'lacks_support': 10} => held
- yelpchi_hotel_ynctx C3_policy_premium: v1.3 {'favors_comparator': 3, 'uncertain': 5} -> Y/N {'favors_comparator': 1, 'lacks_support': 5, 'uncertain': 2} => held
- yelpchi_hotel_ynctx C4_graph_vs_B5: v1.3 {'favors_first': 5, 'uncertain': 11} -> Y/N {'uncertain': 6, 'lacks_support': 10} => count shift (descriptive)
  agreement (v1.3 -> Y/N): {('favors_first', 'uncertain'): 1, ('uncertain', 'lacks_support'): 12, ('favors_first', 'lacks_support'): 4, ('uncertain', 'uncertain'): 10, ('favors_comparator', 'favors_comparator'): 2, ('favors_comparator', 'lacks_support'): 9, ('favors_comparator', 'uncertain'): 2}
- yelpchi_restaurant_ynctx C1_C2_graph_vs_B6: v1.3 {'favors_comparator': 15, 'uncertain': 1} -> Y/N {'favors_comparator': 7, 'lacks_support': 2, 'uncertain': 7} => held
- yelpchi_restaurant_ynctx C3_policy_premium: v1.3 {'favors_comparator': 7, 'uncertain': 1} -> Y/N {'favors_comparator': 3, 'lacks_support': 1, 'uncertain': 4} => held
- yelpchi_restaurant_ynctx C4_graph_vs_B5: v1.3 {'favors_comparator': 15, 'uncertain': 1} -> Y/N {'uncertain': 12, 'favors_comparator': 2, 'lacks_support': 2} => count shift (descriptive)
  agreement (v1.3 -> Y/N): {('favors_comparator', 'uncertain'): 22, ('favors_comparator', 'lacks_support'): 5, ('favors_comparator', 'favors_comparator'): 10, ('uncertain', 'uncertain'): 1, ('uncertain', 'favors_comparator'): 2}
- yelpchi_hotel_yn C1_C2_graph_vs_B6: v1.3 {'favors_comparator': 10, 'uncertain': 6} -> Y/N {'uncertain': 6, 'lacks_support': 10} => held
- yelpchi_hotel_yn C3_policy_premium: v1.3 {'favors_comparator': 3, 'uncertain': 5} -> Y/N {'uncertain': 3, 'lacks_support': 5} => held
- yelpchi_hotel_yn C4_graph_vs_B5: v1.3 {'favors_first': 5, 'uncertain': 11} -> Y/N {'uncertain': 6, 'lacks_support': 10} => count shift (descriptive)
  agreement (v1.3 -> Y/N): {('favors_first', 'uncertain'): 1, ('uncertain', 'lacks_support'): 12, ('favors_first', 'lacks_support'): 4, ('uncertain', 'uncertain'): 10, ('favors_comparator', 'uncertain'): 4, ('favors_comparator', 'lacks_support'): 9}
- yelpchi_restaurant_yn C1_C2_graph_vs_B6: v1.3 {'favors_comparator': 15, 'uncertain': 1} -> Y/N {'uncertain': 14, 'lacks_support': 2} => held
- yelpchi_restaurant_yn C3_policy_premium: v1.3 {'favors_comparator': 7, 'uncertain': 1} -> Y/N {'uncertain': 7, 'lacks_support': 1} => held
- yelpchi_restaurant_yn C4_graph_vs_B5: v1.3 {'favors_comparator': 15, 'uncertain': 1} -> Y/N {'uncertain': 14, 'lacks_support': 2} => count shift (descriptive)
  agreement (v1.3 -> Y/N): {('favors_comparator', 'uncertain'): 32, ('favors_comparator', 'lacks_support'): 5, ('uncertain', 'uncertain'): 3}
