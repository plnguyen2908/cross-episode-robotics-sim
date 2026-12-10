"""Dataset terminology, independent of stable on-disk split identifiers."""

SET_NAMES = {
    'train': 'fine-tuning set',
    'test_two_rooms': 'two-room evaluation set',
    'test_multi_room': 'multi-room evaluation set',
}


def normalize_split(split):
    return 'train' if split == 'fine_tuning' else split


def split_metadata(split):
    split = normalize_split(split)
    return dict(set_name=SET_NAMES[split],
                stage='fine-tuning stage' if split == 'train' else 'evaluation stage')
