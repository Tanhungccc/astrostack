#include <graphics.h>
#include <stdio.h>
#include <conio.h>

// Định nghĩa tọa độ gốc và kích thước của biểu đồ trên màn hình
#define ORIGIN_X 100
#define ORIGIN_Y 400
#define SCALE 40 // Mỗi đơn vị trên biểu đồ tương đương 40 pixel

// Khai báo cấu trúc điểm Pixel
typedef struct {
    int id;
    int b1;
    int b2;
} Pixel;

int main() {
    // Khởi tạo cửa sổ đồ họa
    int gd = DETECT, gm;
    initgraph(&gd, &gm, (char*)"");

    // Dữ liệu 9 pixel từ bài toán
    Pixel pixels[9] = {
        {1, 1, 6}, {2, 1, 5}, {3, 2, 5},
        {4, 6, 1}, {5, 6, 2}, {6, 5, 1},
        {7, 3, 6}, {8, 2, 6}, {9, 2, 1}
    };

    // Vẽ Tiêu đề
    setcolor(WHITE);
    settextstyle(DEFAULT_FONT, HORIZ_DIR, 2);
    outtextxy(120, 30, (char*)"2D Spectral Feature Space (B1 vs B2)");

    // Vẽ Trục X (B1) và Trục Y (B2)
    line(ORIGIN_X, ORIGIN_Y, ORIGIN_X + 360, ORIGIN_Y); // Trục X
    line(ORIGIN_X, ORIGIN_Y, ORIGIN_X, ORIGIN_Y - 320); // Trục Y

    // Nhãn cho các trục
    settextstyle(DEFAULT_FONT, HORIZ_DIR, 1);
    outtextxy(ORIGIN_X + 320, ORIGIN_Y + 15, (char*)"B1 (X)");
    outtextxy(ORIGIN_X - 40, ORIGIN_Y - 300, (char*)"B2 (Y)");

    // Vẽ lưới và các vạch chia tọa độ (Grid & Ticks)
    int i;
    char label[3];
    for (i = 0; i <= 8; i++) {
        // Vạch chia và số trên trục X
        int x = ORIGIN_X + i * SCALE;
        line(x, ORIGIN_Y, x, ORIGIN_Y + 5);
        sprintf(label, "%d", i);
        outtextxy(x - 3, ORIGIN_Y + 10, label);

        // Vạch chia và số trên trục Y
        int y = ORIGIN_Y - i * SCALE;
        line(ORIGIN_X - 5, y, ORIGIN_X, y);
        sprintf(label, "%d", i);
        outtextxy(ORIGIN_X - 20, y - 3, label);

        // Vẽ lưới mờ (optional)
        if (i > 0) {
            setcolor(DARKGRAY);
            line(x, ORIGIN_Y, x, ORIGIN_Y - 320);
            line(ORIGIN_X, y, ORIGIN_X + 360, y);
            setcolor(WHITE);
        }
    }

    // Vẽ các điểm pixel lên không gian
    for (i = 0; i < 9; i++) {
        // Chuyển đổi tọa độ thực tế sang tọa độ pixel màn hình đồ họa
        int screenX = ORIGIN_X + pixels[i].b1 * SCALE;
        int screenY = ORIGIN_Y - pixels[i].b2 * SCALE;

        // Vẽ điểm (hình tròn đặc màu xanh/đỏ)
        setcolor(YELLOW);
        setfillstyle(SOLID_FILL, YELLOW);
        fillellipse(screenX, screenY, 5, 5); // Vẽ chấm tròn 5px

        // Viết nhãn của Pixel (ví dụ: P1, P2...)
        char pLabel[15];
        sprintf(pLabel, "P%d(%d,%d)", pixels[i].id, pixels[i].b1, pixels[i].b2);
        setcolor(CYAN);
        outtextxy(screenX + 8, screenY - 5, pLabel);
    }

    // Chờ người dùng nhấn phím để thoát
    getch();
    closegraph();
    return 0;
}