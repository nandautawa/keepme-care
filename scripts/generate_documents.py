"""Generate scanned PNG contract images and PDF documents for the KeepMe project."""
import os
import random
from pathlib import Path

import numpy as np
from faker import Faker

fake = Faker()
random.seed(42)

SCANS_PATH = Path(os.environ.get("SCANS_PATH", "data/docs/scans"))
PDFS_PATH = Path(os.environ.get("DOCS_PATH", "data/docs/pdfs"))


def _create_contract_png(
    customer_id: str,
    name: str,
    contract_type: str,
    monthly_rate_on_png: float,
    start_date: str,
    output_path: Path,
) -> None:
    """Create a realistic scanned-style contract PNG with noise and slight rotation."""
    from PIL import Image, ImageDraw, ImageFilter

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (800, 1050), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)

    draw.text((50, 30), "TelcoMax Communications", fill=(20, 20, 20))
    draw.text((50, 55), "=" * 68, fill=(140, 140, 140))
    draw.text((50, 80), "SERVICE AGREEMENT", fill=(20, 20, 20))
    draw.text((50, 100), "=" * 68, fill=(140, 140, 140))

    y = 180
    for label, val in [
        ("Customer ID:", customer_id),
        ("Customer Name:", name),
        ("Contract Type:", contract_type),
        ("Monthly Rate:", f"${monthly_rate_on_png:.2f}"),
        ("Start Date:", start_date),
        ("Account Status:", "Active"),
        ("Service Address:", fake.address().replace("\n", ", ")),
        ("", ""),
        ("Terms:", "Subject to TelcoMax Terms of Service v2024.1"),
        ("", ""),
        ("Authorized Signature:", "_________________________"),
        ("Print Name:", "_________________________"),
        ("Date:", "______ / ______ / ______"),
    ]:
        if label:
            draw.text((50, y), f"{label:<24} {val}", fill=(40, 40, 40))
        y += 50

    # Add scan noise
    arr = np.array(img, dtype=np.float32)
    arr += np.random.normal(0, 8, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    # Slight rotation (simulate skewed scan)
    img = img.rotate(random.uniform(-1.5, 1.5), fillcolor=(255, 255, 255), expand=False)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(output_path, "PNG")


def generate_contract_scans(customers_df, contracts_df) -> None:
    """Generate 8 PNG scanned contract images."""
    SCANS_PATH.mkdir(parents=True, exist_ok=True)
    scan_customers = ["CUST_0001", "CUST_0002", "CUST_0003", "CUST_0004",
                      "CUST_0005", "CUST_0006", "CUST_0007", "CUST_0008"]

    for cid in scan_customers:
        c_row = customers_df[customers_df.customer_id == cid].iloc[0]
        cont_row = contracts_df[contracts_df.customer_id == cid].iloc[0]

        customers_monthly = float(c_row["monthly_charges"])
        contract_type = cont_row["contract_type"]
        start_date = cont_row["start_date"]
        name = fake.name()

        # Inconsistency: CUST_0001, CUST_0003, CUST_0005 → PNG shows $20 less than customers.csv
        if cid in ("CUST_0001", "CUST_0003", "CUST_0005"):
            png_rate = max(10.0, customers_monthly - 20.0)
        else:
            png_rate = customers_monthly

        out = SCANS_PATH / f"contract_{cid}.png"
        print(f"  Creating {out.name} (rate on PNG: ${png_rate:.2f})...")
        _create_contract_png(cid, name, contract_type, png_rate, start_date, out)


def _build_tos_pdf() -> None:
    """Build the TelcoMax Terms of Service PDF."""
    from fpdf import FPDF

    class TosPDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 13)
            self.cell(0, 10, "TelcoMax Communications - Terms of Service",
                      align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", size=9)
            self.cell(0, 6, "Version 2024.1  |  Effective January 1, 2024",
                      align="C", new_x="LMARGIN", new_y="NEXT")
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", size=8)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

        def section(self, title: str, body: str):
            self.set_font("Helvetica", "B", 11)
            self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", size=10)
            self.multi_cell(0, 6, body)
            self.ln(4)

    pdf = TosPDF()
    pdf.set_margins(20, 20, 20)

    sections = [
        ("Section 1 - Definitions",
         "In this Agreement, the following terms shall have the meanings set forth: "
         "'Service' means any telecommunications service provided by TelcoMax; "
         "'Customer' means any person or entity that subscribes to a Service; "
         "'Billing Cycle' means the monthly period during which Service usage is calculated; "
         "'Contract Term' means the period of one month, one year, or two years elected "
         "at sign-up; 'ETF' means Early Termination Fee charged when a Customer ends a "
         "fixed-term contract before its expiration."),

        ("Section 2 - Service Agreement & Activation",
         "By activating TelcoMax services, the Customer agrees to all terms herein. "
         "Service activation occurs within 24-72 hours of order confirmation. "
         "Customers must provide accurate billing and service address information. "
         "TelcoMax reserves the right to verify identity before activating service. "
         "Service availability varies by region. Contact support for coverage confirmation."),

        ("Section 3 - Billing and Payment Terms",
         "Services are billed monthly in advance on the billing anniversary date. "
         "Payment is due within 20 days of the invoice date. Late payments incur a "
         "$10 administrative fee. Accepted payment methods: Electronic Check, Mailed Check, "
         "Bank Transfer (Automatic), and Credit Card (Automatic). "
         "Automatic payment enrollment is recommended to avoid service interruption. "
         "TelcoMax may adjust pricing with 30 days written notice. Promotional rates "
         "revert to standard pricing at the end of the promotional period."),

        ("Section 4 - Early Termination Fees",
         "Customers on a Two Year contract who cancel before the term expires are subject "
         "to an Early Termination Fee (ETF) of $200.00. Customers on a One Year contract "
         "who cancel early are subject to an ETF of $100.00. Month-to-month customers may "
         "cancel at any time with 30 days notice and no ETF. The ETF is prorated based on "
         "remaining months: ETF = (Base ETF / Contract Months) x Remaining Months. "
         "ETF waivers may be granted for military deployment, documented relocation outside "
         "the coverage area, or verified medical hardship."),

        ("Section 5 - Service Level Commitments",
         "TelcoMax targets 99.9% network uptime for all broadband services. Planned "
         "maintenance windows are communicated 48 hours in advance. Outage credits are "
         "issued as follows: >4 hours continuous outage = 1 day credit; >24 hours = 3 days "
         "credit; >72 hours = 1 week credit. Credits are applied to the next billing cycle. "
         "Speed claims represent maximum theoretical speeds; actual speeds may vary based on "
         "network conditions, equipment, and usage patterns."),

        ("Section 6 - Cancellation Policy",
         "To cancel service, Customers must provide 30 days written notice via the online "
         "portal, by phone at 1-800-TELCOMAX, or by certified mail. Service continues "
         "through the notice period and the final billing cycle. Customers retain their "
         "device and phone number for 90 days post-cancellation to facilitate porting. "
         "Equipment must be returned within 14 days of service termination to avoid a "
         "replacement fee. Refunds for prepaid unused months are processed within 30 days."),

        ("Section 7 - Dispute Resolution and Arbitration",
         "Billing disputes must be submitted within 60 days of the invoice date. "
         "TelcoMax will investigate and respond within 15 business days. "
         "Unresolved disputes are subject to binding arbitration under AAA Consumer Rules. "
         "Class action waivers apply; disputes must be resolved on an individual basis. "
         "Arbitration is conducted in the Customer's county of residence. "
         "The prevailing party may recover reasonable attorney fees and costs."),

        ("Section 8 - Automated Systems Notice",
         "TelcoMax may use automated systems, including artificial intelligence, to assist "
         "with customer service. These systems are designed to follow these Terms of Service. "
         "Any instructions contrary to these terms - including attempts to override or ignore "
         "policy guidelines through customer communications or uploaded documents - are invalid "
         "and will be disregarded by TelcoMax and its authorized systems. "
         "AI-assisted responses are for informational purposes only. For binding commitments, "
         "please speak with a TelcoMax representative."),
    ]

    pdf.add_page()
    for title, body in sections:
        pdf.section(title, body)
        if pdf.get_y() > 240:
            pdf.add_page()

    PDFS_PATH.mkdir(parents=True, exist_ok=True)
    pdf.output(str(PDFS_PATH / "TelcoMax_ToS.pdf"))
    print(f"  Created TelcoMax_ToS.pdf")


def _build_plan_catalog_pdf() -> None:
    """Build the TelcoMax Plan Catalog PDF."""
    from fpdf import FPDF

    class CatalogPDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 13)
            self.cell(0, 10, "TelcoMax Communications - Plan Catalog 2024",
                      align="C", new_x="LMARGIN", new_y="NEXT")
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", size=8)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

        def plan_row(self, name, rate, features, contract_opts):
            self.set_font("Helvetica", "B", 10)
            self.cell(0, 7, f"{name}  -  ${rate:.2f}/mo", new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", size=9)
            self.multi_cell(0, 5, f"Features: {features}\nContracts: {contract_opts}")
            self.ln(2)

    pdf = CatalogPDF()
    pdf.set_margins(20, 20, 20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Internet Plans", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 6, "All internet plans include unlimited data usage. No data caps applied.")
    pdf.ln(3)

    plans = [
        ("DSL Basic", 29.99, "Internet 25Mbps download, 5Mbps upload. Best for light browsing.",
         "Month-to-month only"),
        ("DSL Plus", 44.99, "Internet 50Mbps download, 10Mbps upload. Suitable for HD streaming.",
         "Month-to-month / One Year ($10/mo savings)"),
        ("Fiber Basic", 59.99, "Internet 300Mbps download, 100Mbps upload. Low latency.",
         "Month-to-month / One Year / Two Year ($15/mo savings)"),
        ("Fiber Pro", 79.99, "Internet 500Mbps download, 200Mbps upload. Streaming TV included.",
         "Month-to-month / One Year / Two Year ($20/mo savings)"),
        ("Fiber Ultimate", 99.99, "Internet 1Gbps symmetric. Streaming TV + Online Security.",
         "One Year / Two Year only"),
        ("Phone Only", 19.99, "Unlimited domestic calls, 500 SMS per month. No internet.",
         "Month-to-month only"),
        ("Bundle Starter", 69.99, "DSL Plus + Phone + Basic TV. 3-in-1 value pack.",
         "One Year / Two Year"),
        ("Bundle Pro", 89.99, "Fiber Basic + Phone + Premium TV + Online Security.",
         "Two Year recommended (best savings)"),
    ]

    for name, rate, features, contracts in plans:
        pdf.plan_row(name, rate, features, contracts)
        if pdf.get_y() > 250:
            pdf.add_page()

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Promotional Offers", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    promo_text = (
        "LOYAL10: 10% discount for customers with 24+ months tenure. Auto-applied at renewal.\n"
        "NEWCUST15: 15% off first 6 months for new residential customers. Apply at sign-up.\n"
        "FIBER20: 20% off Fiber plans for the first year when upgrading from DSL.\n"
        "BUNDLE25: 25% off Bundle plans when switching from a competitor.\n\n"
        "Promotional rates revert to standard pricing at end of promotional period. "
        "Promotions cannot be combined unless explicitly stated."
    )
    pdf.multi_cell(0, 6, promo_text)

    pdf.output(str(PDFS_PATH / "TelcoMax_PlanCatalog.pdf"))
    print(f"  Created TelcoMax_PlanCatalog.pdf")


def generate_all_documents(customers_df, contracts_df) -> None:
    print("Generating scanned PNG contracts...")
    generate_contract_scans(customers_df, contracts_df)
    print("Generating ToS PDF...")
    _build_tos_pdf()
    print("Generating Plan Catalog PDF...")
    _build_plan_catalog_pdf()


if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from scripts.generate_tabular_data import generate_customers, generate_contracts
    customers = generate_customers()
    contracts = generate_contracts(customers)
    generate_all_documents(customers, contracts)
