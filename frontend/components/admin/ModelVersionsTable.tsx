import { memo } from "react";
import { Loader2, RefreshCw, Trophy } from "lucide-react";
import type { ModelVersionSummary } from "@/services/endpoints/admin.service";

interface Props {
  models: ModelVersionSummary[];
  loading: boolean;
  deployLoading: string | null;
  reviewer: string;
  onDeploy: (id: string) => void;
}

function ModelVersionsTableInner({ models, loading, deployLoading, reviewer, onDeploy }: Props) {
  return (
    <div className="mt-10">
      <div className="mb-4 flex items-center gap-2">
        <Trophy className="h-5 w-5 text-pet" />
        <h2 className="text-base font-semibold">Model Versions</h2>
        {loading && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}
      </div>

      {models.length === 0 && !loading && (
        <div className="rounded-lg border bg-card p-6 text-center text-sm text-muted-foreground">
          No models trained yet. Run a retrain above.
        </div>
      )}

      {models.length > 0 && (
        <div className="overflow-x-auto rounded-lg border">
          <table className="w-full text-left text-sm" aria-label="Trained model versions">
            <caption className="sr-only">
              List of all trained model versions with their kernel, accuracy, status, and deploy action
            </caption>
            <thead className="border-b bg-muted/50 text-xs uppercase text-muted-foreground">
              <tr>
                <th scope="col" className="px-4 py-2">Version</th>
                <th scope="col" className="px-4 py-2">Kernel</th>
                <th scope="col" className="px-4 py-2">Accuracy</th>
                <th scope="col" className="px-4 py-2">Val Acc</th>
                <th scope="col" className="px-4 py-2">Classes</th>
                <th scope="col" className="px-4 py-2">Size</th>
                <th scope="col" className="px-4 py-2">Status</th>
                <th scope="col" className="px-4 py-2">Actions</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m._id} className="border-b last:border-0 hover:bg-muted/30">
                  <td className="px-4 py-2 font-medium">{m.version}</td>
                  <td className="px-4 py-2 text-muted-foreground">{m.kernel}</td>
                  <td className="px-4 py-2">
                    {m.accuracy != null ? `${(m.accuracy * 100).toFixed(1)}%` : "-"}
                  </td>
                  <td className="px-4 py-2">
                    {m.val_accuracy != null ? `${(m.val_accuracy * 100).toFixed(1)}%` : "-"}
                  </td>
                  <td className="px-4 py-2 text-muted-foreground">{m.classes.length}</td>
                  <td className="px-4 py-2 text-muted-foreground">
                    {m.model_size_bytes != null ? `${(m.model_size_bytes / 1024).toFixed(0)} KB` : "-"}
                  </td>
                  <td className="px-4 py-2">
                    {m.is_active ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-xs font-medium text-emerald-700">
                        <Trophy className="h-3 w-3" />
                        Active
                      </span>
                    ) : (
                      <span className="text-xs text-muted-foreground">Standby</span>
                    )}
                  </td>
                  <td className="px-4 py-2">
                    {!m.is_active && (
                      <button
                        type="button"
                        onClick={() => onDeploy(m._id)}
                        disabled={deployLoading === m._id || !reviewer.trim()}
                        className="flex items-center gap-1 rounded-md border border-pet/40 px-2.5 py-1 text-xs font-medium text-pet transition-colors hover:bg-pet-muted disabled:opacity-50"
                      >
                        {deployLoading === m._id ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <RefreshCw className="h-3 w-3" />
                        )}
                        Deploy
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export const ModelVersionsTable = memo(ModelVersionsTableInner);
