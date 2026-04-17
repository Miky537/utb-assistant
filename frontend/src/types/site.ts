export interface NewsItem {
  id: number
  title: string
  date: string
  excerpt: string
  category: string
  image?: string
}

export interface Program {
  code: string
  name: string
  level: 'Bc.' | 'Mgr.' | 'Ph.D.'
  duration: string
  form: string
}

export interface ContactInfo {
  department: string
  address: string
  phone: string
  email: string
  hours: string
}

export interface NavItem {
  label: string
  href: string
}
