import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fireEvent } from "@testing-library/react";
import { UploadZone } from "@/components/features/upload/upload-zone";
import { validateImageFile } from "@/lib/image";

function makeFile(name: string, type: string, content = "x"): File {
  return new File([content], name, { type });
}

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]);

describe("validateImageFile", () => {
  it("rejects unsupported file types", async () => {
    const result = await validateImageFile(makeFile("notes.txt", "text/plain"));
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/unsupported image type/i);
  });

  it("rejects empty files as corrupted", async () => {
    const result = await validateImageFile(makeFile("empty.png", "image/png", ""));
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/empty or corrupted/i);
  });

  it("accepts a valid image and reports its dimensions", async () => {
    const result = await validateImageFile(new File([PNG_BYTES], "pet.png", { type: "image/png" }));
    expect(result.ok).toBe(true);
    expect(result.width).toBe(100);
    expect(result.height).toBe(100);
    expect(result.dataUrl).toMatch(/^data:image\/png;base64,/);
  });

  it("rejects oversized files", async () => {
    const big = new File([new Uint8Array(3 * 1024 * 1024)], "big.png", { type: "image/png" });
    const result = await validateImageFile(big, 2);
    expect(result.ok).toBe(false);
    expect(result.error).toMatch(/maximum allowed is 2/i);
  });
});

describe("UploadZone", () => {
  it("renders the dropzone with a browse button", () => {
    render(<UploadZone files={[]} onFilesChange={() => undefined} />);
    expect(screen.getByText("Drop photos here")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /browse your files/i })).toBeInTheDocument();
  });

  it("ignores files of unsupported types (type guard is enforced)", async () => {
    const onFilesChange = vi.fn();
    const { container } = render(<UploadZone files={[]} onFilesChange={onFilesChange} />);
    const input = container.querySelector("input[type='file']") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [makeFile("notes.txt", "text/plain")] } });
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(onFilesChange).not.toHaveBeenCalled();
  });

  it("rejects empty files as corrupted", async () => {
    const user = userEvent.setup();
    const onRejected = vi.fn();
    const { container } = render(
      <UploadZone files={[]} onFilesChange={() => undefined} onRejected={onRejected} />,
    );
    const input = container.querySelector("input[type='file']") as HTMLInputElement;
    await user.upload(input, makeFile("empty.png", "image/png", ""));
    await waitFor(() => expect(onRejected).toHaveBeenCalled());
    expect(onRejected.mock.calls[0][0]).toMatch(/empty or corrupted/i);
  });

  it("accepts a valid PNG and reports it via onFilesChange", async () => {
    const user = userEvent.setup();
    const onFilesChange = vi.fn();
    const { container } = render(<UploadZone files={[]} onFilesChange={onFilesChange} />);
    const input = container.querySelector("input[type='file']") as HTMLInputElement;
    const file = new File([PNG_BYTES], "pet.png", { type: "image/png" });
    await user.upload(input, file);
    await waitFor(() => expect(onFilesChange).toHaveBeenCalledTimes(1));
    const added = onFilesChange.mock.calls[0][0] as { file: File; width: number }[];
    expect(added[0].file.name).toBe("pet.png");
    expect(added[0].width).toBe(100);
  });

  it("caps the number of accepted files", async () => {
    const user = userEvent.setup();
    const onRejected = vi.fn();
    const { container } = render(
      <UploadZone files={[]} maxFiles={2} onFilesChange={() => undefined} onRejected={onRejected} />,
    );
    const input = container.querySelector("input[type='file']") as HTMLInputElement;
    await user.upload(input, [
      new File([PNG_BYTES], "a.png", { type: "image/png" }),
      new File([PNG_BYTES], "b.png", { type: "image/png" }),
      new File([PNG_BYTES], "c.png", { type: "image/png" }),
    ]);
    await waitFor(() => expect(onRejected).toHaveBeenCalled());
    expect(onRejected.mock.calls[0][0]).toMatch(/max 2/i);
  });

  it("removes a file from the selection", async () => {
    const user = userEvent.setup();
    const onFilesChange = vi.fn();
    const files = [
      {
        id: "1",
        file: makeFile("pet.png", "image/png"),
        dataUrl: "data:image/png;base64,AAA",
        width: 100,
        height: 100,
        sizeMb: 0.1,
      },
    ];
    render(<UploadZone files={files} onFilesChange={onFilesChange} />);
    const remove = screen.getByRole("button", { name: /remove/i });
    await user.click(remove);
    expect(onFilesChange).toHaveBeenCalledWith([]);
  });
});
