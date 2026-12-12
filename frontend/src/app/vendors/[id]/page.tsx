import { Suspense } from "react"

import { VendorView } from "@/components/vendor-view"
import { Skeleton } from "@/components/ui/skeleton"

// Same as the job page: the id is URL data, so it is read inside a Suspense boundary.
export default function VendorPage({ params }: PageProps<"/vendors/[id]">) {
  return (
    <Suspense fallback={<Skeleton className="h-64 w-full rounded-xl" />}>
      <VendorView params={params} />
    </Suspense>
  )
}
