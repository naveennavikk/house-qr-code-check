"""Damaged plates reviewed by eye (December 2026), by reason; index = house ID.
scratched: the QR code is scratched, rubbed or marked; torn: the plate is bent, torn or crumpled;
holes: too many nails or nail holes in the plate. Not used: no plate in the photo, or no damage visible."""
SCRATCHED = "A237204 A503757 C118281 A551231 H307830 I806416 K34389 K178239".split()
TORN = "A238698 C119586 H522352 H522386 I777528 I779723 I780353 I780928 I780962 I806155 I822607 I853696 I853906 K4002".split()
HOLES = """H307898 H521605 I781439 I799661 I801967 I806172 I822832 I826129 I834619 I853599 I874348 I874435 I876365 K267168
K3343 K33506 K853551 I872325""".split()
NOT_USED = "H13872 I826142 K85355 A236711 G720467 H13874 H13879 H13888 I806131 I875246".split()
# Plates of training/data/damage_eval/ulb (Dec 2026) with extra nails or nail holes: neither clearly damaged nor clearly fine.
ULB_NOT_USED = "I872318 I872319 I872321".split()
