"""Author a packaged Tableau workbook (.twbx) for the BankOps dashboard.

Reads data/tableau_public/bankops_dashboard.csv (one tidy table; the Chart column
selects which rows each worksheet uses) and writes reports/BankOps_Dashboard.twbx
in Tableau 2026.2 format: three worksheets plus one dashboard.
"""
import uuid
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "tableau_public" / "bankops_dashboard.csv"
OUT = ROOT / "reports" / "BankOps_Dashboard.twbx"
TWB_NAME = "BankOps_Dashboard.twb"
DS = "federated.bankops0dashboard0data01"
CONN = "textscan.bankops0csv0connection01"
COLS = [("Chart", "string"), ("Label", "string"), ("Group", "string"), ("Month", "string"),
        ("Value", "real"), ("CI_Low", "real"), ("CI_High", "real")]


def uid():
    return "{" + str(uuid.uuid4()).upper() + "}"


def datasource():
    rel_cols = "\n".join(f"            <column datatype='{t}' name='{n}' ordinal='{i}' />" for i, (n, t) in enumerate(COLS))
    meta = []
    for i, (n, t) in enumerate(COLS):
        rtype = {"string": 129, "date": 7, "real": 5}[t]
        agg = "Count" if t in ("string", "date") else "Sum"
        meta.append(f"""          <metadata-record class='column'>
            <remote-name>{n}</remote-name>
            <remote-type>{rtype}</remote-type>
            <local-name>[{n}]</local-name>
            <parent-name>[bankops_dashboard.csv]</parent-name>
            <remote-alias>{n}</remote-alias>
            <ordinal>{i}</ordinal>
            <local-type>{t}</local-type>
            <aggregation>{agg}</aggregation>
            <contains-null>true</contains-null>
          </metadata-record>""")
    roles = []
    for n, t in COLS:
        if t == "real":
            roles.append(f"      <column caption='{n.replace('_', ' ')}' datatype='real' name='[{n}]' role='measure' type='quantitative' />")
        elif t == "date":
            roles.append(f"      <column caption='{n}' datatype='date' name='[{n}]' role='dimension' type='ordinal' />")
        else:
            roles.append(f"      <column caption='{n}' datatype='string' name='[{n}]' role='dimension' type='nominal' />")
    relation = f"""<relation connection='{CONN}' name='bankops_dashboard.csv' table='[bankops_dashboard#csv]' type='table'>
          <columns character-set='UTF-8' header='yes' locale='en_US' separator=','>
{rel_cols}
          </columns>
        </relation>"""
    return f"""    <datasource caption='BankOps dashboard data' inline='true' name='{DS}' version='18.1'>
      <connection class='federated'>
        <named-connections>
          <named-connection caption='bankops_dashboard' name='{CONN}'>
            <connection class='textscan' directory='Data/tableau_public' filename='bankops_dashboard.csv' password='' server='' />
          </named-connection>
        </named-connections>
        {relation}
        <metadata-records>
{chr(10).join(meta)}
        </metadata-records>
      </connection>
      <aliases enabled='yes' />
{chr(10).join(roles)}
      <layout dim-ordering='alphabetic' dim-percentage='0.5' measure-ordering='alphabetic' measure-percentage='0.4' show-structure='true' />
    </datasource>"""


def ci(col, deriv, kind, short):
    pivot_type = {"nk": "nominal", "qk": "quantitative", "ok": "ordinal"}[kind]
    return (f"<column-instance column='[{col}]' derivation='{deriv}' name='[{short}:{col}:{kind}]' "
            f"pivot='key' type='{pivot_type}' />"), f"[{DS}].[{short}:{col}:{kind}]"


def worksheet(name, chart, rows, cols, mark, color=None, title=None):
    chart_ci, chart_ref = ci("Chart", "None", "nk", "none")
    insts = {chart_ci}
    for x in (rows, cols, color):
        if x:
            insts.add(x[0])
    deps = "\n".join(f"            {i}" for i in sorted(insts))
    cols_decl = "\n".join(f"            <column datatype='{t}' name='[{n}]' role='{'measure' if t == 'real' else 'dimension'}' "
                          f"type='{'quantitative' if t == 'real' else ('ordinal' if t == 'date' else 'nominal')}' />"
                          for n, t in COLS if any(f"[{n}]" in i for i in insts))
    enc = f"""
            <encodings>
              <color column='{color[1]}' />
            </encodings>""" if color else ""
    ttl = f"""
      <layout-options>
        <title>
          <formatted-text>
            <run>{escape(title)}</run>
          </formatted-text>
        </title>
      </layout-options>""" if title else ""
    return f"""    <worksheet name='{name}'>{ttl}
      <table>
        <view>
          <datasources>
            <datasource caption='BankOps dashboard data' name='{DS}' />
          </datasources>
          <datasource-dependencies datasource='{DS}'>
{cols_decl}
{deps}
          </datasource-dependencies>
          <filter class='categorical' column='{chart_ref}'>
            <groupfilter function='member' level='[none:Chart:nk]' member='&quot;{chart}&quot;' user:ui-domain='database' user:ui-enumeration='inclusive' user:ui-marker='enumerate' />
          </filter>
          <slices>
            <column>{chart_ref}</column>
          </slices>
          <aggregation value='true' />
        </view>
        <style />
        <panes>
          <pane id='1' selection-relaxation-option='selection-relaxation-allow'>
            <view>
              <breakdown value='auto' />
            </view>
            <mark class='{mark}' />{enc}
          </pane>
        </panes>
        <rows>{rows[1]}</rows>
        <cols>{cols[1]}</cols>
      </table>
      <simple-id uuid='{uid()}' />
    </worksheet>"""


def main():
    label = ci("Label", "None", "nk", "none")
    group = ci("Group", "None", "nk", "none")
    value_sum = ci("Value", "Sum", "qk", "sum")
    value_avg = ci("Value", "Avg", "qk", "avg")
    month = ci("Month", "None", "nk", "none")
    sheets = [
        ("Where the time goes", "Phases", label, value_sum, "Bar", None,
         "Funded loans: share of elapsed time by phase (%)"),
        ("Rework adds days every month", "Monthly", value_avg, month, "Line", label,
         "Median days to funding, with vs without incomplete-files rework"),
        ("Drivers of delay", "Drivers", label, value_avg, "Bar", group,
         "Regression: % change in duration (funded cases, HC3)"),
    ]
    ws_xml = "\n".join(worksheet(n, c, r, k, m, col, t) for n, c, r, k, m, col, t in sheets)
    windows = "\n".join(f"""    <window class='worksheet' name='{n}'>
      <cards>
        <edge name='left'>
          <strip size='160'>
            <card type='pages' />
            <card type='filters' />
            <card type='marks' />
          </strip>
        </edge>
        <edge name='top'>
          <strip size='2147483647'>
            <card type='columns' />
          </strip>
          <strip size='2147483647'>
            <card type='rows' />
          </strip>
          <strip size='30'>
            <card type='title' />
          </strip>
        </edge>
      </cards>
      <simple-id uuid='{uid()}' />
    </window>""" for n, *_ in sheets)
    viewpoints = "\n".join(f"        <viewpoint name='{n}' />" for n, *_ in sheets)
    dashboard = f"""  <dashboards>
    <dashboard name='BankOps Overview'>
      <layout-options>
        <title>
          <formatted-text>
            <run>BankOps: where loan-application time goes (BPI Challenge 2017, 31,509 real applications)</run>
          </formatted-text>
        </title>
      </layout-options>
      <size maxheight='900' maxwidth='1400' minheight='900' minwidth='1400' sizing-mode='fixed' />
      <datasources />
      <zones>
        <zone h='100000' id='2' type-v2='layout-basic' w='100000' x='0' y='0'>
          <zone h='6000' id='3' type-v2='title' w='100000' x='0' y='0' />
          <zone h='47000' id='4' name='Where the time goes' type-v2='visual' w='50000' x='0' y='6000' />
          <zone h='47000' id='5' name='Drivers of delay' type-v2='visual' w='50000' x='50000' y='6000' />
          <zone h='47000' id='6' name='Rework adds days every month' type-v2='visual' w='100000' x='0' y='53000' />
        </zone>
      </zones>
      <simple-id uuid='{uid()}' />
    </dashboard>
  </dashboards>"""
    dash_window = f"""    <window class='dashboard' maximized='true' name='BankOps Overview'>
      <viewpoints>
{viewpoints}
      </viewpoints>
      <active id='-1' />
      <simple-id uuid='{uid()}' />
    </window>"""
    twb = f"""<?xml version='1.0' encoding='utf-8' ?>
<!-- build 20262.26.0912.1023 -->
<workbook original-version='18.1' source-build='2026.2.3 (20262.26.0912.1023)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <document-format-change-manifest>
    <SheetIdentifierTracking />
    <WindowsPersistSimpleIdentifiers />
  </document-format-change-manifest>
  <preferences />
  <datasources>
{datasource()}
  </datasources>
  <worksheets>
{ws_xml}
  </worksheets>
{dashboard}
  <windows>
{windows}
{dash_window}
  </windows>
</workbook>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.parent / TWB_NAME).write_text(twb, encoding="utf-8")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(TWB_NAME, twb)
        df = pd.read_csv(CSV, dtype=str)
        df["Month"] = df["Month"].str[:7]  # "2016-01": a plain text month, no date derivation needed
        z.writestr("Data/tableau_public/bankops_dashboard.csv", df.to_csv(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
