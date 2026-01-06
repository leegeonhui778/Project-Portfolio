
import {
  Users,
  Contact,
  Package,
  TrendingUp,
  Target,
  Activity,
  UserCheck,
  ShoppingCart,
  AlertTriangle,
  FileText,
  Calendar,
  DollarSign,
  BarChart3,
  Home,
  ChevronRight
} from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';
import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarHeader,
} from '@/components/ui/sidebar';

const menuItems = [
  {
    title: '대시보드',
    url: '/',
    icon: Home,
  },
  {
    title: '고객',
    url: '/customers',
    icon: Users,
  },
  {
    title: '연락처',
    url: '/contacts',
    icon: Contact,
  },
  {
    title: '제품',
    url: '/products',
    icon: Package,
  },
  {
    title: '예측',
    url: '/predictions',
    icon: TrendingUp,
  },
  {
    title: '세그먼트',
    url: '/segments',
    icon: Target,
  },
  {
    title: '영업 활동',
    url: '/sales-activities',
    icon: Activity,
  },
  {
    title: '참여',
    url: '/engagements',
    icon: UserCheck,
  },
  {
    title: '주문',
    url: '/orders',
    icon: ShoppingCart,
  },
  {
    title: '이슈',
    url: '/issues',
    icon: AlertTriangle,
  },
  {
    title: '클레임',
    url: '/claims',
    icon: FileText,
  },
  {
    title: '영업 접촉 예측',
    url: '/sales-contact-forecast',
    icon: Calendar,
  },
  {
    title: '고객 수익 등급',
    url: '/customer-profit-grade',
    icon: DollarSign,
  },
  {
    title: '고객 주문 예측',
    url: '/customer-order-forecast',
    icon: BarChart3,
  },
];

export function AppSidebar() {
  const location = useLocation();

  return (
    <Sidebar className="border-r border-border">
      <SidebarHeader className="border-b border-border px-6 py-4">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-primary rounded-lg flex items-center justify-center">
            <BarChart3 className="w-5 h-5 text-primary-foreground" />
          </div>
          <div>
            <h1 className="text-lg font-semibold">비즈니스 대시보드</h1>
            <p className="text-xs text-muted-foreground">종합 관리 시스템</p>
          </div>
        </div>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel className="px-6 py-2 text-xs font-medium text-muted-foreground">
            메뉴
          </SidebarGroupLabel>
          <SidebarGroupContent className="px-3">
            <SidebarMenu>
              {menuItems.map((item) => (
                <SidebarMenuItem key={item.title}>
                  <SidebarMenuButton 
                    asChild 
                    isActive={location.pathname === item.url}
                    className="w-full justify-start gap-3 px-3 py-2 text-sm"
                  >
                    <Link to={item.url} className="flex items-center gap-3">
                      <item.icon className="w-4 h-4" />
                      <span>{item.title}</span>
                      <ChevronRight className="w-3 h-3 ml-auto opacity-0 group-hover:opacity-100 transition-opacity" />
                    </Link>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
    </Sidebar>
  );
}
