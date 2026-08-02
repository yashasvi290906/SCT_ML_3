"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle,
  ExternalLink,
  FlaskConical,
  Loader2,
  Play,
  Search,
  Shield,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";

import {
  approveContribution,
  deployModel,
  getContribution,
  listContributions,
  listModels,
  rejectContribution,
  requestMoreInfo,
  runRetrain,
} from "@/services/endpoints/admin.service";
import type {
  AdminContributionDetail,
  AdminContributionSummary,
  ModelVersionSummary,
  RetrainingReport,
} from "@/services/endpoints/admin.service";
import { getDatasetVersion } from "@/services/endpoints/dataset.service";
import type { DatasetVersionInfo } from "@/services/endpoints/dataset.service";
import { ModelVersionsTable } from "@/components/admin/ModelVersionsTable";
import { ReviewModal } from "@/components/admin/ReviewModal";

type StatusTab = "pending" | "approved" | "rejected" | "needs_info";

const TABS: { key: StatusTab; label: string; color: string }[] = [
  { key: "pending", label: "Pending", color: "text-amber-600" },
  { key: "approved", label: "Approved", color: "text-emerald-600" },
  { key: "rejected", label: "Rejected", color: "text-red-600" },
  { key: "needs_info", label: "Needs Info", color: "text-blue-600" },
];

type ActionModal =
  | { type: "reject"; id: string }
  | { type: "request-info"; id: string }
  | null;

function getInitialReviewer(): string {
  if (typeof window === "undefined") return "";
  return sessionStorage.getItem("admin_reviewer") ?? "";
}

export default function AdminPage() {
  const [reviewer, setReviewer] = useState(getInitialReviewer);
  const [tab, setTab] = useState<StatusTab>("pending");
  const [items, setItems] = useState<AdminContributionSummary[]>([]);
  const [loading, setLoading] = useState(true); // loading stays true until first fetch resolves
  const [selected, setSelected] = useState<AdminContributionDetail | null>(
    null,
  );
  const [detailLoading, setDetailLoading] = useState(false);
  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [modal, setModal] = useState<ActionModal>(null);
  const [reason, setReason] = useState("");
  const [versionInfo, setVersionInfo] = useState<DatasetVersionInfo | null>(null);

  const [retrainLoading, setRetrainLoading] = useState(false);
  const [retrainReport, setRetrainReport] = useState<RetrainingReport | null>(null);
  const [modelList, setModelList] = useState<ModelVersionSummary[]>([]);
  const [modelListLoading, setModelListLoading] = useState(false);
  const [deployLoading, setDeployLoading] = useState<string | null>(null);

  const deltaPositive = useMemo(
    () => retrainReport?.comparison != null && Number(retrainReport.comparison.accuracy_delta) >= 0,
    [retrainReport?.comparison],
  );

  const active = useRef(true);
  const loadId = useRef(0);

  const saveReviewer = useCallback((name: string) => {
    setReviewer(name);
    sessionStorage.setItem("admin_reviewer", name);
  }, []);

  const fetchItems = useCallback(async (status: StatusTab) => {
    const id = ++loadId.current;
    setLoading(true);
    try {
      const res = await listContributions(status);
      if (id === loadId.current) setItems(res.items);
    } catch {
      if (id === loadId.current) setItems([]);
    } finally {
      if (id === loadId.current) setLoading(false);
    }
  }, []);

  const fetchModels = useCallback(async () => {
    setModelListLoading(true);
    try {
      const res = await listModels();
      if (active.current) setModelList(res.items);
    } catch {
      if (active.current) setModelList([]);
    } finally {
      if (active.current) setModelListLoading(false);
    }
  }, []);

  // initial load on mount
  useEffect(() => {
    active.current = true;
    const id = ++loadId.current;
    listContributions("pending").then((res) => {
      if (id === loadId.current) setItems(res.items);
    }).catch(() => {
      if (id === loadId.current) setItems([]);
    }).finally(() => {
      if (id === loadId.current) setLoading(false);
    });

    getDatasetVersion().then((v) => {
      if (active.current) setVersionInfo(v);
    }).catch(() => {});

    listModels().then((res) => {
      if (active.current) setModelList(res.items);
    }).catch(() => {
      if (active.current) setModelList([]);
    }).finally(() => {
      if (active.current) setModelListLoading(false);
    });
    return () => { active.current = false; };
  }, []);

  const switchTab = useCallback((t: StatusTab) => {
    setTab(t);
    setSelected(null);
    setMessage(null);
    fetchItems(t);
  }, [fetchItems]);

  const selectItem = useCallback(async (id: string) => {
    if (selected?._id === id) {
      setSelected(null);
      return;
    }
    setDetailLoading(true);
    try {
      const doc = await getContribution(id);
      setSelected(doc);
    } catch {
      setSelected(null);
    } finally {
      setDetailLoading(false);
    }
  }, [selected?._id]);

  const handleApprove = useCallback(async (id: string) => {
    setActionLoading(id);
    setMessage(null);
    try {
      const res = await approveContribution(id, reviewer.trim());
      setMessage(res.message);
      setSelected(null);
      fetchItems(tab);
    } catch (err: unknown) {
      setMessage(
        `Error: ${err instanceof Error ? err.message : "Request failed"}`,
      );
    } finally {
      setActionLoading(null);
    }
  }, [reviewer, tab, fetchItems]);

  const handleReject = useCallback(async (id: string) => {
    if (!reason.trim()) return;
    setActionLoading(id);
    setMessage(null);
    try {
      const res = await rejectContribution(id, reviewer.trim(), reason.trim());
      setMessage(res.message);
      setModal(null);
      setReason("");
      setSelected(null);
      fetchItems(tab);
    } catch (err: unknown) {
      setMessage(
        `Error: ${err instanceof Error ? err.message : "Request failed"}`,
      );
    } finally {
      setActionLoading(null);
    }
  }, [reviewer, reason, tab, fetchItems]);

  const handleRequestInfo = useCallback(async (id: string) => {
    if (!reason.trim()) return;
    setActionLoading(id);
    setMessage(null);
    try {
      const res = await requestMoreInfo(id, reviewer.trim(), reason.trim());
      setMessage(res.message);
      setModal(null);
      setReason("");
      setSelected(null);
      fetchItems(tab);
    } catch (err: unknown) {
      setMessage(
        `Error: ${err instanceof Error ? err.message : "Request failed"}`,
      );
    } finally {
      setActionLoading(null);
    }
  }, [reviewer, reason, tab, fetchItems]);

  const handleRetrain = useCallback(async (mode: "dry_run" | "full") => {
    if (!reviewer.trim()) {
      setMessage("Enter your reviewer name first.");
      return;
    }
    setRetrainLoading(true);
    setRetrainReport(null);
    setMessage(null);
    try {
      const res = await runRetrain(mode);
      if (active.current) {
        setMessage(res.message);
        if (res.report) setRetrainReport(res.report);
      }
    } catch (err: unknown) {
      if (active.current) {
        setMessage(
          `Retrain error: ${err instanceof Error ? err.message : "Request failed"}`,
        );
      }
    } finally {
      if (active.current) setRetrainLoading(false);
      fetchModels();
      getDatasetVersion().then((v) => {
        if (active.current) setVersionInfo(v);
      }).catch(() => {});
    }
  }, [reviewer, fetchModels]);

  const handleDeploy = useCallback(async (modelId: string) => {
    if (!reviewer.trim()) return;
    setDeployLoading(modelId);
    setMessage(null);
    try {
      const res = await deployModel(modelId, reviewer.trim());
      setMessage(res.message);
      fetchModels();
    } catch (err: unknown) {
      setMessage(
        `Deploy error: ${err instanceof Error ? err.message : "Request failed"}`,
      );
    } finally {
      setDeployLoading(null);
    }
  }, [reviewer, fetchModels]);

  return (
    <div className="content-container py-12">
      <div className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <Shield className="h-6 w-6 text-pet" />
          <div>
            <h1 className="text-2xl font-bold tracking-tight">
              Admin — Review Contributions
            </h1>
            <p className="text-sm text-muted-foreground">
              Moderate user-submitted breed contributions
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="admin-reviewer" className="text-xs text-muted-foreground">Reviewer:</label>
          <input
            id="admin-reviewer"
            type="text"
            value={reviewer}
            onChange={(e) => saveReviewer(e.target.value)}
            placeholder="Your name"
            className="w-40 rounded-md border border-input bg-background px-2.5 py-1.5 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-pet"
          />
        </div>
      </div>

      {message && (
        <div className="mb-6 flex items-center gap-2 rounded-lg border border-pet/30 bg-pet-muted px-4 py-3 text-sm text-pet">
          <CheckCircle className="h-4 w-4 shrink-0" />
          {message}
        </div>
      )}

      {/* ── Dataset version panel ───────────────────────────────── */}
      {versionInfo && versionInfo.version_number !== "0.0.0" && (
        <div className="mb-6 rounded-lg border bg-card px-4 py-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-1 text-sm">
            <span className="font-medium text-pet">
              v{versionInfo.version_number}
            </span>
            <span className="text-muted-foreground">
              {versionInfo.total_images.toLocaleString()} images
            </span>
            <span className="text-muted-foreground">
              {versionInfo.total_breeds} breeds
            </span>
            {versionInfo.added_images > 0 && (
              <span className="text-xs text-muted-foreground">
                (+{versionInfo.added_images} images in this version)
              </span>
            )}
            {versionInfo.added_breeds.length > 0 && (
              <span className="text-xs text-muted-foreground">
                New: {versionInfo.added_breeds.join(", ")}
              </span>
            )}
          </div>
        </div>
      )}

      {/* ── Retraining panel ────────────────────────────────────── */}
      <div className="mb-6 rounded-lg border bg-card p-4">
        <div className="mb-3 flex items-center gap-2">
          <FlaskConical className="h-5 w-5 text-pet" />
          <h2 className="text-base font-semibold">Retraining Pipeline</h2>
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => handleRetrain("dry_run")}
            disabled={retrainLoading || !reviewer.trim()}
            className="flex items-center gap-1.5 rounded-lg border border-pet/40 px-4 py-2 text-sm font-medium text-pet transition-colors hover:bg-pet-muted disabled:opacity-50"
          >
            {retrainLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <BarChart3 className="h-4 w-4" />
            )}
            Dry Run
          </button>
          <button
            type="button"
            onClick={() => handleRetrain("full")}
            disabled={retrainLoading || !reviewer.trim()}
            className="flex items-center gap-1.5 rounded-lg bg-pet px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-pet/90 disabled:opacity-50"
          >
            {retrainLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Full Retrain
          </button>
        </div>

        {retrainReport && (
          <div className="mt-4 space-y-2 text-sm">
            <h3 className="font-medium text-pet">Report</h3>
            <div className="grid grid-cols-2 gap-x-6 gap-y-1 sm:grid-cols-4">
              <div>
                <span className="text-muted-foreground">Samples</span>
                <p className="font-medium">
                  {String(retrainReport.dataset?.n_samples ?? "-")}
                </p>
              </div>
              <div>
                <span className="text-muted-foreground">Features</span>
                <p className="font-medium">
                  {String(retrainReport.dataset?.n_features ?? "-")}
                </p>
              </div>
              <div>
                <span className="text-muted-foreground">Breeds</span>
                <p className="font-medium">
                  {String(retrainReport.dataset?.n_breeds ?? "-")}
                </p>
              </div>
              <div>
                <span className="text-muted-foreground">Time</span>
                <p className="font-medium">
                  {retrainReport.training_time_seconds.toFixed(1)}s
                </p>
              </div>
            </div>

            {retrainReport.comparison && (
              <div className="mt-2 rounded-md border bg-muted/40 p-3">
                <p className="mb-1 text-xs font-medium text-muted-foreground">
                  vs previous model
                </p>
                <div className="grid grid-cols-2 gap-x-6 gap-y-1 sm:grid-cols-3">
                  <div>
                    <span className="text-muted-foreground">Accuracy Δ</span>
                    <p className={`font-medium ${deltaPositive ? "text-emerald-600" : "text-red-600"}`}>
                      {deltaPositive ? "+" : ""}
                      {(Number(retrainReport.comparison.accuracy_delta) * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Prev</span>
                    <p className="font-medium">
                      {retrainReport.comparison.prev_version ?? "-"} —
                      {(Number(retrainReport.comparison.prev_accuracy) * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div>
                    <span className="text-muted-foreground">New</span>
                    <p className="font-medium">
                      {retrainReport.comparison.new_version ?? "-"} —
                      {(Number(retrainReport.comparison.new_accuracy) * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>
              </div>
            )}

            {retrainReport.model_version && (
              <p className="text-xs text-muted-foreground">
                Model v{retrainReport.model_version} saved (id: {retrainReport.model_id.slice(0, 8)}…)
                — deploy below.
              </p>
            )}
          </div>
        )}
      </div>

      <div className="mb-6 flex gap-2 border-b pb-2" role="tablist" aria-label="Contribution status">
        {TABS.map((t) => (
          <button
            key={t.key}
            id={`tab-${t.key}`}
            type="button"
            role="tab"
            aria-selected={tab === t.key}
            aria-controls={`tabpanel-${t.key}`}
            onClick={() => switchTab(t.key)}
            className={`px-4 py-2 text-sm font-medium transition-colors ${
              tab === t.key
                ? "border-b-2 border-pet text-pet"
                : "text-muted-foreground hover:text-foreground"
            } ${t.color}`}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-5">
        <div className="lg:col-span-2" role="tabpanel" id={`tabpanel-${tab}`} aria-labelledby={`tab-${tab}`}>
          {loading ? (
            <div className="flex items-center justify-center py-12">
              <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
            </div>
          ) : items.length === 0 ? (
            <div className="rounded-lg border bg-card p-8 text-center text-sm text-muted-foreground">
              <Search className="mx-auto mb-2 h-8 w-8 opacity-40" />
              No {tab} contributions found.
            </div>
          ) : (
            <ul className="space-y-2">
              {items.map((item) => (
                <li key={item._id}>
                  <button
                    type="button"
                    onClick={() => selectItem(item._id)}
                    className={`w-full rounded-lg border px-4 py-3 text-left text-sm transition-colors ${
                      selected?._id === item._id
                        ? "border-pet bg-pet-muted"
                        : "bg-card hover:border-muted-foreground/40"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{item.breed_name}</span>
                      <span className="text-xs capitalize text-muted-foreground">
                        {item.species}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-3 text-xs text-muted-foreground">
                      <span>
                        {item.image_count} image
                        {item.image_count !== 1 && "s"}
                      </span>
                      <span className="capitalize">
                        {item.contribution_type.replace("_", " ")}
                      </span>
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="lg:col-span-3">
          {detailLoading ? (
            <div className="flex items-center justify-center py-12">
              <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
            </div>
          ) : selected ? (
            <div className="rounded-lg border bg-card p-6">
              <div className="mb-4 flex items-start justify-between">
                <div>
                  <h2 className="text-lg font-semibold">
                    {selected.breed_name}
                  </h2>
                  <p className="text-sm capitalize text-muted-foreground">
                    {selected.species} &middot;{" "}
                    {selected.contribution_type.replace("_", " ")}
                  </p>
                </div>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                    selected.status === "pending"
                      ? "bg-amber-100 text-amber-700"
                      : selected.status === "approved"
                        ? "bg-emerald-100 text-emerald-700"
                        : selected.status === "rejected"
                          ? "bg-red-100 text-red-700"
                          : "bg-blue-100 text-blue-700"
                  }`}
                >
                  {selected.status.replace("_", " ")}
                </span>
              </div>

              <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
                {selected.origin && (
                  <>
                    <dt className="text-muted-foreground">Origin</dt>
                    <dd>{selected.origin}</dd>
                  </>
                )}
                {selected.description && (
                  <>
                    <dt className="text-muted-foreground">Description</dt>
                    <dd className="col-span-2">{selected.description}</dd>
                  </>
                )}
                {selected.notes && (
                  <>
                    <dt className="text-muted-foreground">Notes</dt>
                    <dd className="col-span-2">{selected.notes}</dd>
                  </>
                )}
                {selected.force && (
                  <>
                    <dt className="text-muted-foreground">Flag</dt>
                    <dd className="text-amber-600">
                      User bypassed duplicate check
                    </dd>
                  </>
                )}
                {selected.reviewed_by && (
                  <>
                    <dt className="text-muted-foreground">Reviewed by</dt>
                    <dd>{selected.reviewed_by}</dd>
                  </>
                )}
                {selected.reviewed_at && (
                  <>
                    <dt className="text-muted-foreground">Reviewed at</dt>
                    <dd>{new Date(selected.reviewed_at).toLocaleString()}</dd>
                  </>
                )}
              </dl>

              {selected.image_urls.length > 0 && (
                <div className="mt-4">
                  <p className="mb-2 text-xs font-medium text-muted-foreground">
                    Images ({selected.image_urls.length})
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {selected.image_urls.map((url, i) => (
                      <div
                        key={i}
                        className="relative flex h-20 w-20 items-center justify-center overflow-hidden rounded-md border bg-muted"
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={url}
                          alt={`Image ${i + 1}`}
                          className="h-full w-full object-cover"
                        />
                        <a
                          href={url}
                          target="_blank"
                          rel="noreferrer"
                          className="absolute right-0.5 top-0.5 flex h-5 w-5 items-center justify-center rounded-full bg-black/50 text-white opacity-0 transition-opacity hover:opacity-100"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {selected.status === "pending" && (
                <div className="mt-6 flex flex-wrap gap-3 border-t pt-4">
                  <button
                    type="button"
                    onClick={() => handleApprove(selected._id)}
                    disabled={
                      !reviewer.trim() || actionLoading === selected._id
                    }
                    className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-emerald-700 disabled:opacity-50"
                  >
                    {actionLoading === selected._id ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <ThumbsUp className="h-4 w-4" />
                    )}
                    Approve
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      setModal({ type: "reject", id: selected._id })
                    }
                    disabled={!reviewer.trim()}
                    className="flex items-center gap-1.5 rounded-lg border border-red-300 px-4 py-2 text-sm font-medium text-red-700 transition-colors hover:bg-red-50 disabled:opacity-50"
                  >
                    <ThumbsDown className="h-4 w-4" />
                    Reject
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      setModal({ type: "request-info", id: selected._id })
                    }
                    disabled={!reviewer.trim()}
                    className="flex items-center gap-1.5 rounded-lg border border-blue-300 px-4 py-2 text-sm font-medium text-blue-700 transition-colors hover:bg-blue-50 disabled:opacity-50"
                  >
                    <AlertTriangle className="h-4 w-4" />
                    Request Info
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="flex items-center justify-center rounded-lg border bg-card py-16 text-sm text-muted-foreground">
              Select a contribution to review
            </div>
          )}
        </div>
      </div>

      <ModelVersionsTable
        models={modelList}
        loading={modelListLoading}
        deployLoading={deployLoading}
        reviewer={reviewer}
        onDeploy={handleDeploy}
      />

      {modal && (
        <ReviewModal
          type={modal.type}
          reason={reason}
          onReasonChange={setReason}
          onConfirm={() =>
            modal.type === "reject"
              ? handleReject(modal.id)
              : handleRequestInfo(modal.id)
          }
          onCancel={() => {
            setModal(null);
            setReason("");
          }}
        />
      )}
    </div>
  );
}
