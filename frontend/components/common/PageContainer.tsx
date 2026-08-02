import { memo } from "react";
import type { ReactNode } from "react";

type PageContainerProps = {
  title: string;
  description: string;
  children?: ReactNode;
};

function PageContainerInner({
  title,
  description,
  children,
}: PageContainerProps) {
  return (
    <div className="content-container py-12">
      <div className="mb-10 space-y-2">
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">
          {title}
        </h1>
        <p className="text-lg text-muted-foreground">{description}</p>
      </div>
      {children}
    </div>
  );
}

export default memo(PageContainerInner);
