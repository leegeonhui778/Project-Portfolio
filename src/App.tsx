
import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar";
import { AppSidebar } from "@/components/AppSidebar";
import Index from "./pages/Index";
import Customers from "./pages/Customers";
import Contacts from "./pages/Contacts";
import NotFound from "./pages/NotFound";

const queryClient = new QueryClient();

const App = () => (
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <Toaster />
      <Sonner />
      <BrowserRouter>
        <SidebarProvider>
          <div className="min-h-screen flex w-full">
            <AppSidebar />
            <main className="flex-1 overflow-auto">
              <div className="border-b border-border px-6 py-3 bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
                <SidebarTrigger className="w-6 h-6" />
              </div>
              <Routes>
                <Route path="/" element={<Index />} />
                <Route path="/customers" element={<Customers />} />
                <Route path="/contacts" element={<Contacts />} />
                <Route path="/products" element={<div className="p-6"><h1 className="text-2xl font-bold">제품 관리</h1><p className="text-muted-foreground mt-2">제품 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/predictions" element={<div className="p-6"><h1 className="text-2xl font-bold">예측 관리</h1><p className="text-muted-foreground mt-2">예측 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/segments" element={<div className="p-6"><h1 className="text-2xl font-bold">세그먼트 관리</h1><p className="text-muted-foreground mt-2">세그먼트 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/sales-activities" element={<div className="p-6"><h1 className="text-2xl font-bold">영업 활동</h1><p className="text-muted-foreground mt-2">영업 활동 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/engagements" element={<div className="p-6"><h1 className="text-2xl font-bold">참여 관리</h1><p className="text-muted-foreground mt-2">참여 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/orders" element={<div className="p-6"><h1 className="text-2xl font-bold">주문 관리</h1><p className="text-muted-foreground mt-2">주문 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/issues" element={<div className="p-6"><h1 className="text-2xl font-bold">이슈 관리</h1><p className="text-muted-foreground mt-2">이슈 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/claims" element={<div className="p-6"><h1 className="text-2xl font-bold">클레임 관리</h1><p className="text-muted-foreground mt-2">클레임 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/sales-contact-forecast" element={<div className="p-6"><h1 className="text-2xl font-bold">영업 접촉 예측</h1><p className="text-muted-foreground mt-2">영업 접촉 예측 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/customer-profit-grade" element={<div className="p-6"><h1 className="text-2xl font-bold">고객 수익 등급</h1><p className="text-muted-foreground mt-2">고객 수익 등급 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="/customer-order-forecast" element={<div className="p-6"><h1 className="text-2xl font-bold">고객 주문 예측</h1><p className="text-muted-foreground mt-2">고객 주문 예측 페이지가 곧 추가됩니다.</p></div>} />
                <Route path="*" element={<NotFound />} />
              </Routes>
            </main>
          </div>
        </SidebarProvider>
      </BrowserRouter>
    </TooltipProvider>
  </QueryClientProvider>
);

export default App;
