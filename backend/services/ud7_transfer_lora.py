import timm
from peft import LoraConfig, get_peft_model

BACKBONE = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def build_classifier(class_count, variant, pretrained=True):
    model = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=class_count)
    if variant == "lora":
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                            target_modules=["qkv"], modules_to_save=["head"])
        return get_peft_model(model, config)
    if variant != "transfer":
        raise ValueError(f"Unknown classifier variant: {variant}")
    return model

