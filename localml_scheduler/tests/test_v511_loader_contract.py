"""A queued budget may use only the actual source-matched training loader."""

from localml_scheduler.adapters.v511_loader_contract import extract_loader_contract


SOURCE = '''
class CandidateAdapter:
    def build_training_loader(self):
        return make_public_loader()

def main():
    train_loader = CandidateAdapter().build_training_loader()
    TRAIN_EPOCHS = 2
    STEPS_PER_EPOCH = len(train_loader)
    TOTAL_OPTIMIZER_UPDATES = TRAIN_EPOCHS * STEPS_PER_EPOCH
    for epoch in range(TRAIN_EPOCHS):
        for batch in train_loader:
            optimizer.step()
'''


def test_same_loader_is_eligible_for_isolated_length_probe():
    contract = extract_loader_contract(SOURCE)
    assert contract is not None
    assert contract.loader_name == "train_loader"
    assert contract.loader_line < contract.steps_line
    assert len(contract.source_sha256) == 64


def test_separate_training_loader_abstains():
    source = SOURCE.replace("CandidateAdapter().build_training_loader()", "other_loader()")
    assert extract_loader_contract(source) is None


def test_single_immediate_adapter_alias_and_module_epoch_constant():
    source = SOURCE.replace(
        "    train_loader = CandidateAdapter().build_training_loader()",
        "    adapter = CandidateAdapter()\n"
        "    train_loader = adapter.build_training_loader()",
    ).replace("def main():", "TRAIN_EPOCHS = 2\n\ndef main():").replace(
        "    TRAIN_EPOCHS = 2\n", "",
    )
    assert extract_loader_contract(source) is not None
    assert extract_loader_contract(source.replace(
        "    train_loader = adapter.build_training_loader()",
        "    inspect(adapter)\n    train_loader = adapter.build_training_loader()",
    )) is None
    assert extract_loader_contract(source.replace(
        "    train_loader = adapter.build_training_loader()",
        "    train_loader = adapter.build_training_loader()\n    adapter = other_adapter()",
    )) is None


def test_parameterized_adapter_or_mutated_loader_abstains():
    assert extract_loader_contract(SOURCE.replace("def build_training_loader(self):",
                                                  "def build_training_loader(self, root):")) is None
    assert extract_loader_contract(SOURCE.replace("    TRAIN_EPOCHS = 2",
                                                  "    train_loader = other_loader()\n    TRAIN_EPOCHS = 2")) is None


def test_main_guard_and_nonmain_guard():
    guarded = SOURCE.replace("def main():\n", "if __name__ == '__main__':\n")
    assert extract_loader_contract(guarded) is not None
    assert extract_loader_contract(guarded.replace("__main__", "other")) is None


def test_validation_after_each_complete_training_epoch_keeps_exact_budget():
    source = SOURCE.replace(
        "            optimizer.step()\n",
        "            optimizer.step()\n"
        "        for row in validation_loader:\n"
        "            validate(row)\n"
        "        if score > best:\n"
        "            save_model()\n",
    )
    assert extract_loader_contract(source) is not None
    assert extract_loader_contract(source.replace(
        "            optimizer.step()", "            if ready:\n                optimizer.step()"
    )) is None
    assert extract_loader_contract(source.replace(
        "            save_model()", "            break"
    )) is None


def test_conditional_schedule_before_unconditional_step_keeps_exact_budget():
    source = SOURCE.replace(
        "            optimizer.step()",
        "            if warmup:\n"
        "                set_warmup_lr()\n"
        "            else:\n"
        "                set_decay_lr()\n"
        "            optimizer.step()",
    )
    assert extract_loader_contract(source) is not None
    assert extract_loader_contract(source.replace(
        "                set_warmup_lr()", "                continue"
    )) is None
    assert extract_loader_contract(source.replace(
        "                set_warmup_lr()", "                optimizer.step()"
    )) is None
