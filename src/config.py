"""Shared configuration: paths, queue mapping, prices (with sources), run settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

SEED = 0
EMBED_MODEL = "google/embeddinggemma-300m"   # loaded from the local HF cache only
CALIB_FRACTION = 0.2                          # stratified share of the official train split
API_SUBSAMPLE = 1000                          # stratified subsample of the official test split for API models
TARGET_ACCURACY = 0.99                        # retained accuracy the abstain threshold must reach on the calibration split
SPEND_CAP_USD = 8.0                           # hard stop for this demo
CLOUD_RUN_VCPU = 2                            # assumed service size for the cost ESTIMATE
CLOUD_RUN_GIB = 2

# Data source: PolyAI BANKING77, CC BY 4.0, Hugging Face revision pinned below.
DATASET = "PolyAI/banking77"
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
DATASET_URLS = {
    s: f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/data/{s}-00000-of-00001.parquet"
    for s in ("train", "test")
}

# 77 BANKING77 intents -> 10 routing queues (owning teams). Every intent appears exactly once.
QUEUES = {
    "card_issuing": ("Card issuing & delivery: ordering, activating, delivering, linking or replacing a physical "
                     "or virtual card, card brand and disposable cards", [
        "activate_my_card", "card_about_to_expire", "card_arrival", "card_delivery_estimate", "card_linking",
        "get_physical_card", "getting_spare_card", "order_physical_card", "getting_virtual_card",
        "get_disposable_virtual_card", "disposable_card_limits", "visa_or_mastercard"]),
    "card_faults": ("Card not working: declined card payments, contactless, card acceptance, PIN changes or "
                    "blocks, card swallowed by ATM, Apple Pay / Google Pay, virtual card not working", [
        "card_not_working", "contactless_not_working", "card_acceptance", "declined_card_payment",
        "virtual_card_not_working", "card_swallowed", "pin_blocked", "change_pin", "apple_pay_or_google_pay"]),
    "fraud_security": ("Fraud & security: lost or stolen card or phone, compromised card, payments, withdrawals "
                       "or direct debits the customer does not recognise", [
        "lost_or_stolen_card", "lost_or_stolen_phone", "compromised_card", "card_payment_not_recognised",
        "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised"]),
    "card_payments_refunds": ("Card payments & refunds: pending or reverted card payments, double charges, refunds, "
                              "extra charges or fees on card payments", [
        "pending_card_payment", "reverted_card_payment?", "transaction_charged_twice", "request_refund",
        "Refund_not_showing_up", "extra_charge_on_statement", "card_payment_fee_charged"]),
    "cash_atm": ("Cash & ATM: ATM support, cash withdrawal fees, declined or pending withdrawals, wrong amount "
                 "of cash dispensed", [
        "atm_support", "cash_withdrawal_charge", "declined_cash_withdrawal", "pending_cash_withdrawal",
        "wrong_amount_of_cash_received"]),
    "transfers": ("Transfers: sending or receiving bank transfers, beneficiaries, cancelled, failed, declined or "
                  "pending transfers, transfer fees and timing", [
        "beneficiary_not_allowed", "cancel_transfer", "declined_transfer", "failed_transfer", "pending_transfer",
        "transfer_fee_charged", "transfer_into_account", "transfer_not_received_by_recipient", "transfer_timing",
        "receiving_money", "balance_not_updated_after_bank_transfer"]),
    "top_ups": ("Top-ups: adding money by card, bank transfer, cash or cheque, auto top-up, top-up limits, fees, "
                "pending, failed or reverted top-ups", [
        "automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card",
        "verify_top_up", "balance_not_updated_after_cheque_or_cash_deposit"]),
    "currency_exchange": ("Currency exchange: exchange rates and fees, exchanging in the app, wrong rate on a card "
                          "payment or cash withdrawal, supported currencies and cards", [
        "exchange_charge", "exchange_rate", "exchange_via_app", "card_payment_wrong_exchange_rate",
        "wrong_exchange_rate_for_cash_withdrawal", "fiat_currency_support", "supported_cards_and_currencies"]),
    "identity_verification": ("Identity verification: verifying identity or source of funds, why verification is "
                              "needed, failed verification, age limits", [
        "unable_to_verify_identity", "verify_my_identity", "why_verify_identity", "verify_source_of_funds",
        "age_limit"]),
    "account_profile": ("Account & profile: editing personal details, closing the account, forgotten passcode, "
                        "which countries are supported", [
        "edit_personal_details", "terminate_account", "passcode_forgotten", "country_support"]),
}
QUEUE_NAMES = list(QUEUES)
INTENT_TO_QUEUE = {i: q for q, (_, intents) in QUEUES.items() for i in intents}

# API models: IDs exactly as returned by models.list on 2026-11-07.
FLASH_LITE = "gemini-3.5-flash-lite"
FLASH = "gemini-3.8-flash"
GEMMA_HOSTED = "gemma-4-26b-a4b-it"
FALLBACK_MODEL = FLASH_LITE   # the Gemini model that takes abstained requests

# USD per 1M tokens, paid tier, standard (non-batch). Fetched 2026-11-07.
PRICE_SOURCE = "https://ai.google.dev/gemini-api/docs/pricing (fetched 2026-11-07)"
PRICES = {
    FLASH_LITE: {"input": 0.30, "output": 2.50},
    # Price valid through 2026-12-31; it doubles to 1.50 / 7.50 from 2027-01-01 (same page).
    FLASH: {"input": 0.75, "output": 3.75},
    # Gemma 4 on the Gemini API: free tier only, paid tier "Not available". Billed cost is 0.
    GEMMA_HOSTED: {"input": 0.0, "output": 0.0},
}
FLASH_PRICE_2027 = {"input": 1.50, "output": 7.50}

# Tuned Flash-Lite baseline: Vertex AI (Gemini Enterprise Agent Platform) supervised fine-tuning of the SAME base
# model as the prompted runs. Tuning runs on the "us" multi-region endpoint (required for Gemini 3+).
VERTEX_PRICE_SOURCE = ("https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing "
                       "(fetched 2026-11-08, Model Tuning + Gemini 3.5 Flash-Lite standard)")
TUNING_PROJECT = "YOUR_PROJECT_ID"  # run with CLOUDSDK_CORE_ACCOUNT set to the project owner's account
TUNING_LOCATION = "us"
TUNING_BASE_MODEL = FLASH_LITE
# Set explicitly so the cost is bounded (the service default is "adjusted to dataset size" and not published).
# 2 epochs over ~8,000 examples keeps the whole demo under SPEND_CAP_USD (3 epochs would cross it).
TUNING_EPOCHS = 2
TUNING_USD_PER_1M_TRAIN_TOKENS = 3.0    # "Gemini 3.5 Flash Lite, Supervised fine-tuning, $0.003 / 1,000 count"
FLASH_LITE_TUNED = "gemini-3.5-flash-lite-tuned"   # key for the tuned endpoint in PRICES and the api caches
# "tuned model endpoint prediction price will be 1.5 times of the base model in non-global region";
# base 3.5 Flash-Lite non-global = 0.33 input / 2.75 output per 1M -> 0.495 / 4.125.
PRICES[FLASH_LITE_TUNED] = {"input": 0.495, "output": 4.125}

# Cloud Run request-based billing, Tier 1 (e.g. us-central1), default prices, free tier ignored.
CLOUD_RUN_SOURCE = "https://cloud.google.com/run/pricing (fetched 2026-11-07, request-based billing, Tier 1)"
CLOUD_RUN_PRICE = {"vcpu_second": 0.000024, "gib_second": 0.0000025, "per_million_requests": 0.40}
