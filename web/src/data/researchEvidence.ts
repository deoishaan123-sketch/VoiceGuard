export type BenchmarkSplit = {
  dataset: string;
  total: number;
  accepted: number;
  rejected: number;
  coverage: string;
  bonaFide: { total: number; accepted: number; rejected: number; acceptance: string };
  spoof: { total: number; accepted: number; rejected: number; acceptance: string };
  rocAuc: string;
  approximateEer: string;
};

export const researchEvidence = {
  experiment: "voxguard_aasist_l_production_path_t1p5_frozen_eval",
  checkpoint: "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985",
  artifacts: {
    calibration: "dbe97c7c778b79bbe84b6204de81d5cdae9f2277bd58ab5816b581384dfab9c1",
    evalMetrics: "e017f011535d49f7dcdf9d5a8aff52f4c98e142bddf72409700da6e591bfd8d7",
    frozenConfig: "eed08d2a44c42e9874c48f45a192efd65dd6f32686cc79c8b7e1c26918de0ac1",
    devMetrics: "b00f55be7b116e92de81de6b5545cfe2a67ec801dacf000320fb1fd040398b59",
  },
  dev: {
    dataset: "ASVspoof 2019 LA DEV", total: 24844, accepted: 18928, rejected: 5916, coverage: "76.1874%",
    bonaFide: { total: 2548, accepted: 1768, rejected: 780, acceptance: "69.3878%" },
    spoof: { total: 22296, accepted: 17160, rejected: 5136, acceptance: "76.9645%" },
    rocAuc: "0.992004", approximateEer: "4.1761%",
  } satisfies BenchmarkSplit,
  eval: {
    dataset: "ASVspoof 2019 LA held-out EVAL", total: 71237, accepted: 53297, rejected: 17940, coverage: "74.8165%",
    bonaFide: { total: 7355, accepted: 4752, rejected: 2603, acceptance: "64.6091%" },
    spoof: { total: 63882, accepted: 48545, rejected: 15337, acceptance: "75.9917%" },
    rocAuc: "0.892844", approximateEer: "18.373%",
  } satisfies BenchmarkSplit,
  threshold: { value: "0.9868", truePositive: 32759, trueNegative: 4575, falsePositive: 177, falseNegative: 15786, fpr: "3.7247%", fnr: "32.5183%", acceptedAccuracy: "70.049%" },
  duration: {
    experiment: "robustness_20260925T091227296369Z", manifest: "2c6f8c934cd54892bf4bddb1a8d96598cf3a9556a49a526698e63f1aec575fcb", config: "a6da08cfc8d4924e05a4b31dc81dc6f46dd3a105621ce9a6e1d40d17367add3e",
    total: 1428, sources: 204, scored: 870, rejected: 558, coverage: "60.9244%", rocAuc: "0.976102", approximateEer: "7.1066%",
    points: [
      { duration: "1.00s", total: 204, accepted: 0, coverage: 0 }, { duration: "1.25s", total: 204, accepted: 0, coverage: 0 },
      { duration: "1.50s", total: 204, accepted: 142, coverage: 69.61 }, { duration: "1.75s", total: 204, accepted: 173, coverage: 84.80 },
      { duration: "2.00s", total: 204, accepted: 181, coverage: 88.73 }, { duration: "2.50s", total: 204, accepted: 186, coverage: 91.18 },
      { duration: "3.00s", total: 204, accepted: 188, coverage: 92.16 },
    ],
  },
  cohorts: [
    { name: "Clean", samples: 12, coverage: "83.33%", auc: "1.0", eer: "0%" },
    { name: "Codec", samples: 12, coverage: "83.33%", auc: "1.0", eer: "0%" },
    { name: "Noise", samples: 24, coverage: "75%", auc: "1.0", eer: "0%" },
    { name: "Short", samples: 36, coverage: "47.22%", auc: "0.9306", eer: "11.11%" },
  ],
} as const;
