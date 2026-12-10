# CanvasXpress plugin for Claude

Interactive scientific charts and dashboards from plain English, powered by
[CanvasXpress](https://www.canvasxpress.org), a mature open JavaScript charting library
built for scientific and bioinformatics data. It covers more than 60 chart types:
heatmaps with dendrograms, volcano and PCA plots, Kaplan-Meier survival curves, violin
and box plots, networks, genome browsers, choropleth and cartogram maps, Sankey
diagrams, and more.

## What this plugin contains

- **The CanvasXpress connector**, a hosted remote server. It turns plain-English
  descriptions into validated CanvasXpress chart configurations, shows live interactive
  charts in the conversation, builds linked multi-panel dashboards from a dataset or a
  link to a table, and answers questions about chart parameters.
- **One skill**, canvasxpress-charts, that guides Claude through the intended tool flow:
  pick a chart type, generate, modify, validate and render, and when to use the
  Kaplan-Meier, map and dashboard tools.

## What it sends

The plugin is a connector reference and one Markdown skill; nothing runs on your
computer. When Claude calls the connector's tools, the chart description and any table
you provide are sent to the CanvasXpress server to build or check the chart. The
[privacy policy](https://www.canvasxpress.org/privacy.html) describes logging and
retention: tool-call logs are deleted after at most 90 days.

## Usage

Ask Claude for a chart or dashboard in plain English:

- "Clustered heatmap of 40 genes by 12 samples with RdBu colors and dendrograms on both axes"
- "Kaplan-Meier survival curve comparing two treatment arms with a risk table"
- "Suggest a dashboard from the penguins dataset"
- "Choropleth map of the US colored by rate per state"

## Links

- [Website](https://www.canvasxpress.org)
- [Source](https://github.com/neuhausi/canvasxpress-mcp)
- [Support](https://www.canvasxpress.org/contact.html)
- License: MIT
