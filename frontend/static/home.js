import { api, $ } from "./lib.js";
import { dotPlot } from "./charts.js";

api("/api/results").then((r) => {
  const rows = r.summary.filter((x) => x.scoring === "rtts_corrected_labels" && x.metric === "mAP50" && x.class === "mean");
  $("tie").append(dotPlot(rows, "mAP50 on RTTS, corrected labels", r.models));
}).catch((e) => { $("tie").textContent = e.message; });
