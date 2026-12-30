DATASET = [

    # PAYMENT
    ("My subscription renewed even though I cancelled it", "PAYMENT"),
    ("The invoice shows an incorrect amount", "PAYMENT"),
    ("My refund hasn't arrived after ten days", "PAYMENT"),
    ("Money was deducted but my order is still unpaid", "PAYMENT"),
    ("My discount code wasn't applied at checkout", "PAYMENT"),
    ("I was billed for a plan I never purchased", "PAYMENT"),

    # AUTHENTICATION
    ("My verification code has expired", "AUTHENTICATION"),
    ("Someone changed my account password", "AUTHENTICATION"),
    ("Google sign-in keeps rejecting my account", "AUTHENTICATION"),
    ("I am locked out after several login attempts", "AUTHENTICATION"),
    ("The password recovery link is no longer valid", "AUTHENTICATION"),
    ("I cannot access my account after changing my phone", "AUTHENTICATION"),

    # TECHNICAL
    ("Uploaded images appear completely blank", "TECHNICAL"),
    ("The application crashes whenever I open settings", "TECHNICAL"),
    ("My dashboard takes forever to load", "TECHNICAL"),
    ("Notifications stopped working after the update", "TECHNICAL"),
    ("The checkout button does nothing when clicked", "TECHNICAL"),
    ("The exported PDF contains missing pages", "TECHNICAL"),

    # FEATURE_REQUEST
    ("It would be nice to schedule messages in advance", "FEATURE_REQUEST"),
    ("Can you introduce a dark mode?", "FEATURE_REQUEST"),
    ("I wish I could export reports in CSV format", "FEATURE_REQUEST"),
    ("Please support multiple languages", "FEATURE_REQUEST"),
    ("Could you add fingerprint login?", "FEATURE_REQUEST"),
    ("I would love an option to customise my dashboard", "FEATURE_REQUEST"),

    # OTHER
    ("What are your customer support hours?", "OTHER"),
    ("I really appreciate your team's help", "OTHER"),
    ("Where is your company headquartered?", "OTHER"),
    ("Are you currently hiring interns?", "OTHER"),
    ("Where can I find your privacy policy?", "OTHER"),
    ("Do you offer product training sessions?", "OTHER")
]