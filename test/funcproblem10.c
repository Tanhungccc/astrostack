#include <stdio.h>
#include <math.h>

int isPrime(int n);

int main(void){
    int N =0;
    printf("Enter N: ");
    scanf("%d",&N);
    int result = isPrime(N);// function call
    printf("%d is %s\n", N, result ? "prime" : "not prime");
    for (int b= 2; b < N ; b++){// tạo vòng lập để từng số được nhập vào và in những số prime
        if N==result 
        printf("prime number up to %d: %d", N,result )
    }
    return 0;



}

int isPrime(int n){
    if (n < 2) {
        return 0;// return true(1) or false(0) dỉrectly
    }
    int a = 0;
    for (int i = 2; i <= sqrt(n); i++) {
        if (n % i == 0) {
            a++;
        }
    }
    return (a == 1) ? 1 : 0;
}// đã có hàm check số prime từ 2 đến n
// cần check từ 2 đến n có bao nhiêu số prime.
    
    

