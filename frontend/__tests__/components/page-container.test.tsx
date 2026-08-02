import { describe, it, expect } from "vitest";
import React from "react";
import ReactDOM from "react-dom/server";

import PageContainer from "@/components/common/PageContainer";

describe("PageContainer", () => {
  it("renders title and description", () => {
    const html = ReactDOM.renderToString(
      React.createElement(PageContainer, {
        title: "Test Title",
        description: "Test Description",
      }),
    );
    expect(html).toContain("Test Title");
    expect(html).toContain("Test Description");
  });

  it("renders children", () => {
    const html = ReactDOM.renderToString(
      React.createElement(
        PageContainer,
        { title: "Test", description: "Desc" },
        React.createElement("p", null, "Child content"),
      ),
    );
    expect(html).toContain("Child content");
  });
});
