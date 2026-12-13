"""Run a small retrieval benchmark in a fresh process with an isolated index."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from backend import config, evaluation, store


# Synthetic policies include similar terms, different limits and paraphrased queries.
DOCUMENTS = {
    "library.pdf": [
        """Borrowing books
Students may borrow twelve books for three weeks. Visiting researchers may take four books for one week.
Renewals are available online until another reader places a hold. Return items at the desk or in the blue box by the south entrance.
Late books incur a fee of one dollar per day. Fees stop accumulating after ten days. Report missing books at the main desk.
Reference materials stay in the reading room. Ask staff for help finding an edition in the closed stacks.
Course reserves have a two-hour loan period and cannot leave the building. The reserve desk closes at six.""",
        """Study rooms
Reserve a group room through the library portal up to seven days ahead. A booking expires after fifteen minutes if nobody checks in.
Guests must sign in at reception. Use headphones in shared areas and take calls outside the quiet zone.
The accessible study room is on the ground floor near the lift. Staff can help adjust desk height.
Group rooms have whiteboards and displays. Borrow adapters at the main desk with a student card.
Food is allowed only in the courtyard. Drinks in sealed containers are permitted at study desks.""",
    ],
    "equipment.pdf": [
        """Equipment loans
Laptop loans last five days. Bring a campus card to the equipment desk to collect a device.
Camera kits are due back within 48 hours. Check the bag for the charger and spare battery before leaving.
Devices must be returned in person. Do not put electronics in the library book return box.
Late laptops incur a fee of eight dollars per day. Report damaged cables before returning the device.
Students can request a replacement charger from the equipment desk. The service counter closes at five on weekdays.""",
        """Technical support
For error E-417, reconnect the display cable before restarting the projector.
To reset a laptop password, visit the service counter with a photo ID. Staff cannot change credentials by phone.
The repair team sends a collection notice by email. Keep the loan receipt until the device has been inspected.
Support appointments are available on weekdays. Reserve a slot online before bringing in a device.
Unclaimed accessories move to lost property after thirty days. Bring a receipt to collect them.""",
    ],
}


def main():
    examples = evaluation.load_dataset(Path(__file__).with_name("benchmark.json"))
    k = 3
    with TemporaryDirectory() as tmp:
        config.DATA_DIR = Path(tmp)
        try:
            for name, pages in DOCUMENTS.items():
                path = Path(tmp) / name
                with pymupdf.open() as pdf:
                    for text in pages:
                        remaining = pdf.new_page().insert_textbox((40, 40, 550, 790), text, fontsize=11)
                        if remaining < 0:
                            raise ValueError(f"Page overflow in {name}")
                    pdf.save(path, no_new_id=True)
                print(store.ingest_pdf(path))
            for strategy in config.STRATEGIES:
                chunks = store.get_chunks(strategy)
                for example in examples:
                    for item in example["evidence"]:
                        if not any(evaluation.evidence_hit(c, item) for c in chunks):
                            raise ValueError(f"Missing evidence for {strategy}: {item}")
            rows = evaluation.run_evaluation(examples, k=k, include_rerank=False)
            print(config.EMBEDDING_MODEL)
            print(evaluation.format_markdown(rows, k, len(examples)))
        finally:
            store.reset_client()


if __name__ == "__main__":
    main()
