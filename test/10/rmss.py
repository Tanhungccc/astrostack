import matplotlib.pyplot as plt

# Dữ liệu B1 (X) và B2 (Y) của 9 Pixel
b1 = [1, 1, 2, 6, 6, 5, 3, 2, 2]
b2 = [6, 5, 5, 1, 2, 1, 6, 6, 1]
labels = [f"P{i+1} ({b1[i]}, {b2[i]})" for i in range(9)]

# Khởi tạo biểu đồ
plt.figure(figsize=(8, 6))
plt.scatter(b1, b2, color='darkblue', s=150, zorder=5, label='Pixel (P1 - P9)')

# Đánh nhãn cho từng điểm ảnh
for i, label in enumerate(labels):
    plt.annotate(label, (b1[i], b2[i]), textcoords="offset points", 
                 xytext=(8,5), ha='left', fontsize=10, fontweight='bold')

# Cài đặt giới hạn các trục tọa độ
plt.xlim(0, 8)
plt.ylim(0, 8)

# Tiêu đề và Tên trục
plt.title("2D Spectral Feature Space (B1 vs B2)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("B1 Reflectance (X)", fontsize=12)
plt.ylabel("B2 Reflectance (Y)", fontsize=12)

# Hiển thị lưới
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper right')

# Hiển thị biểu đồ ra màn hình
plt.show()